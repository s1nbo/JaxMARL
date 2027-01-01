"""Settlers of Catan for 2 to 4 players, in JAX.

The number of players is fixed when the environment is created and sizes every
array. Seats are absolute in `State` and relative ("me, next player, ...") in
observations and in actions that name a player, so one network can play every
seat.

All chance (dice, steals, development card draws) comes from the key passed to
`step`. The state holds no key and no deck order, only how many of each card
are left, so any saved state can be replayed with new luck.
"""

import json
import warnings
from functools import partial
from typing import Dict, NamedTuple, Tuple

import jax
import jax.numpy as jnp
import numpy as np
from flax import struct
from jaxtyping import Array, Bool, Int, PRNGKeyArray

from jaxmarl.environments.multi_agent_env import (
    Actions,
    Dones,
    Infos,
    MultiAgentEnv,
    Observations,
    Rewards,
)
from jaxmarl.environments.spaces import Box, Discrete

from . import board as B
from .belief import resample_hidden, update_belief
from .roads import blocked_nodes, longest_road

# Phases of the game: what the acting player has to decide.
SETUP_SETTLEMENT, SETUP_ROAD, ROLL, DISCARD, ROBBER, TRADE, MAIN, FREE_ROADS = range(8)
PHASE_NAMES = (
    "setup_settlement",
    "setup_road",
    "roll",
    "discard",
    "robber",
    "trade",
    "main",
    "free_roads",
)
NUM_PHASES = len(PHASE_NAMES)

# Development cards.
KNIGHT, YEAR_OF_PLENTY, MONOPOLY, ROAD_BUILDING, VICTORY_POINT = range(5)
DEV_NAMES = ("knight", "year_of_plenty", "monopoly", "road_building", "victory_point")
DEV_DECK = np.array([14, 2, 2, 2, 5])
BANK_SIZE = 19

# Costs in wood, brick, sheep, wheat, ore.
ROAD_COST = np.array([1, 1, 0, 0, 0])
SETTLEMENT_COST = np.array([1, 1, 1, 1, 0])
CITY_COST = np.array([0, 0, 0, 2, 3])
DEV_COST = np.array([0, 0, 1, 1, 1])
MAX_SETTLEMENTS, MAX_CITIES, MAX_ROADS = 5, 4, 15

# Action kinds, in the order in which they appear in the action space.
KINDS = (
    "roll",
    "end_turn",
    "buy_dev",
    "play_knight",
    "play_road_building",
    "play_year_of_plenty",
    "play_monopoly",
    "bank_trade",
    "discard",
    "move_robber",
    "build_road",
    "build_settlement",
    "build_city",
    "finish_trading",
    "noop",
)
KIND = {name: i for i, name in enumerate(KINDS)}

YOP_PAIRS = np.array([(i, j) for i in range(5) for j in range(i, 5)])
BANK_TRADES = np.array([(g, r) for g in range(5) for r in range(5) if g != r])


@struct.dataclass
class State:
    """Full game state, hidden cards included. P is the number of players."""

    # Board layout, fixed during a game.
    tile_resource: Int[Array, "19"]  # 5 is the desert
    tile_number: Int[Array, "19"]  # 0 on the desert
    port_type: Int[Array, "9"]  # 5 is a 3:1 port
    # Pieces. Owners are absolute seats, -1 if empty.
    robber: Int[Array, ""]
    node_owner: Int[Array, "54"]
    node_level: Int[Array, "54"]  # 0 empty, 1 settlement, 2 city
    edge_owner: Int[Array, "72"]
    # Cards.
    hands: Int[Array, "P 5"]
    bank: Int[Array, "5"]
    dev_hand: Int[Array, "P 5"]  # includes the cards in dev_new
    dev_new: Int[Array, "P 5"]  # bought this turn, not playable yet
    dev_played: Int[Array, "P 5"]
    dev_deck: Int[Array, "5"]
    # Bonuses.
    road_length: Int[Array, "P"]
    longest_road: Int[Array, ""]  # seat, -1 if nobody
    largest_army: Int[Array, ""]  # seat, -1 if nobody
    # Turn.
    first_player: Int[Array, ""]
    turn_player: Int[Array, ""]
    acting_player: Int[Array, ""]  # differs from turn_player while discarding
    phase: Int[Array, ""]
    return_phase: Int[Array, ""]  # phase after the robber or free roads
    setup_index: Int[Array, ""]  # setup turns finished, 0 to 2P
    setup_node: Int[Array, ""]  # settlement that the next setup road touches
    dev_played_this_turn: Bool[Array, ""]
    free_roads: Int[Array, ""]
    to_discard: Int[Array, "P"]
    turn: Int[Array, ""]
    # Last public event, so that a sequence of observations is a full history.
    last_kind: Int[Array, ""]
    last_actor: Int[Array, ""]
    last_dice: Int[Array, "2"]  # last roll, 0 before the first
    last_gain: Int[Array, "P 5"]  # public card changes, without a stolen card
    last_victim: Int[Array, ""]  # seat robbed by the last action, or -1
    last_stolen: Int[Array, ""]  # resource; only thief and victim see it
    # What each seat (first axis) can infer about all hands; see `belief.py`.
    belief: Int[Array, "P K P 5"]
    belief_failed: Bool[Array, "P"]
    # Outcome.
    winner: Int[Array, ""]  # -1 while nobody has won
    done: Bool[Array, ""]
    step: Int[Array, ""]


# The order of the rolls with `dice="known"`: all 36 results once. With two players each
# seat always gets the same half, so this is the first seed that makes the halves alike.
KNOWN_ROLLS = np.random.default_rng(287).permutation(
    [(a, b) for a in range(1, 7) for b in range(1, 7)]
)


class Chance(NamedTuple):
    """Everything random that one step can need."""

    dice: Int[Array, "2"]
    stolen: Int[Array, ""]  # resource taken if this action robs somebody
    dev_card: Int[Array, ""]  # card drawn if this action buys one
    pays: Int[Array, ""] | int = 1  # how often a roll pays (see `dice`)


def _draw(key, counts):
    """Draw one card from a pile given as counts. 0 if the pile is empty."""
    ticket = jax.random.randint(key, (), 0, jnp.maximum(counts.sum(), 1))
    return jnp.argmax(jnp.cumsum(counts) > ticket)


class Catan(MultiAgentEnv):
    """Catan as a JaxMARL environment.

    Args:
        num_agents: 2, 3 or 4 players.
        victory_points: points needed to win.
        player_trading: adds a trade phase after the roll. The offers are not
            implemented yet, so the phase can only be left again.
        show_bank_counts: show exact bank counts to players. With 2 players
            they reveal the opponent's hand, so they are hidden by default and
            players only see whether each resource is available.
        number_placement: "spiral" (letters in order, random corner) or
            "random".
        random_first_player: if False, seat 0 always starts.
        bank_shortage: when a roll asks for more than the bank holds, "official"
            pays what is left if a single player is affected and nobody
            otherwise; "none" pays nobody in either case, as Catanatron does.
        win_reward, loss_reward: given to each player when somebody wins.
        vp_reward: reward per public victory point gained (negative if lost).
        dice: how much luck the rolls bring. "random" is the real game. "double":
            a roll pays twice or not at all, with equal chance, so as many cards
            on average. "known": the rolls follow one order of the 36 results,
            the same in every game, and everybody sees where in it the game is.
        open_cards: everybody sees all cards, also the rest of the two piles.
        max_steps: the game is cut off without a winner after this many actions.
        belief_particles: samples used per player to track what is known about
            unseen steals. Only `resample_hidden` with 3 or 4 players needs
            them (try 64 or more). They slow the game down several times, so
            they are off by default. With 2 players there is nothing to track.
    """

    def __init__(
        self,
        num_agents: int = 2,
        victory_points: int = 10,
        player_trading: bool = False,
        show_bank_counts: bool = False,
        number_placement: str = "spiral",
        random_first_player: bool = True,
        bank_shortage: str = "official",
        win_reward: float = 1.0,
        loss_reward: float = 0.0,
        vp_reward: float = 0.0,
        max_steps: int = 3000,
        belief_particles: int = 0,
        dice: str = "random",
        open_cards: bool = False,
    ):
        if not 2 <= num_agents <= 4:
            raise ValueError("Catan needs 2 to 4 players")
        if victory_points < 3:
            raise ValueError("Everybody has 2 points after setup; use 3 or more")
        if number_placement not in ("spiral", "random"):
            raise ValueError(f"Unknown number_placement {number_placement!r}")
        if bank_shortage not in ("official", "none"):
            raise ValueError(f"Unknown bank_shortage {bank_shortage!r}")
        if dice not in ("random", "double", "known"):
            raise ValueError(f"Unknown dice {dice!r}")
        if player_trading:
            warnings.warn(
                "Player trading is not implemented yet: the trade phase exists "
                "but no offers can be made.",
                stacklevel=2,
            )
        super().__init__(num_agents=num_agents)
        self.num_players = num_agents
        self.victory_points = victory_points
        self.player_trading = player_trading
        self.show_bank_counts = show_bank_counts
        self.number_placement = number_placement
        self.random_first_player = random_first_player
        self.bank_shortage = bank_shortage
        self.win_reward = win_reward
        self.loss_reward = loss_reward
        self.vp_reward = vp_reward
        self.max_steps = max_steps
        # nothing to keep track of when all cards are open
        track = num_agents > 2 and not open_cards
        self.belief_particles = belief_particles if track else 0
        self.dice = dice
        self.open_cards = open_cards

        self._build_actions()
        self._build_obs_layout()
        self.action_spaces = {a: Discrete(self.num_actions) for a in self.agents}
        # Counts are scaled to about [0, 1]; a few can go above 1 or below 0.
        self.observation_spaces = {
            a: Box(low=-2.0, high=5.0, shape=(self.obs_size,)) for a in self.agents
        }

    @property
    def name(self) -> str:
        return "Catan"

    @property
    def agent_classes(self) -> dict:
        return {"player": self.agents}

    def config(self) -> dict:
        """Settings needed to rebuild this environment."""
        names = (
            "num_agents victory_points player_trading show_bank_counts "
            "number_placement random_first_player bank_shortage win_reward "
            "loss_reward vp_reward max_steps belief_particles dice open_cards"
        ).split()
        return {n: getattr(self, n) for n in names}

    # ------------------------------------------------------------------ actions

    def _build_actions(self):
        """Lay out the action space and the lookup tables for its entries.

        A robber action is (tile, victim), where victim 0 means "nobody" and
        victim i is the player i seats after the one acting. The trade block
        comes last (before noop), so turning trading on moves no other action.
        """
        P = self.num_agents
        sizes = {
            "roll": 1,
            "end_turn": 1,
            "buy_dev": 1,
            "play_knight": 1,
            "play_road_building": 1,
            "play_year_of_plenty": len(YOP_PAIRS),
            "play_monopoly": 5,
            "bank_trade": len(BANK_TRADES),
            "discard": 5,
            "move_robber": B.NUM_TILES * P,
            "build_road": B.NUM_EDGES,
            "build_settlement": B.NUM_NODES,
            "build_city": B.NUM_NODES,
            "finish_trading": int(self.player_trading),
            "noop": 1,
        }
        self.action_slices, start = {}, 0
        for kind in KINDS:
            self.action_slices[kind] = slice(start, start + sizes[kind])
            start += sizes[kind]
        self.num_actions = start
        self.noop = start - 1
        self._action_kind = np.concatenate(
            [np.full(sizes[k], i) for i, k in enumerate(KINDS)]
        )
        self._action_arg = np.concatenate([np.arange(sizes[k]) for k in KINDS])

    def action_id(self, kind: str, arg: int = 0) -> int:
        """Index of an action, e.g. `action_id("build_road", 12)`."""
        s = self.action_slices[kind]
        if not 0 <= arg < s.stop - s.start:
            raise ValueError(f"{kind} has no argument {arg}")
        return s.start + arg

    def action_name(self, action: int) -> str:
        """Readable name of an action."""
        kind, arg = KINDS[self._action_kind[action]], int(self._action_arg[action])
        res = B.RESOURCE_NAMES
        if kind == "play_year_of_plenty":
            return f"{kind} {'+'.join(res[r] for r in YOP_PAIRS[arg])}"
        if kind == "bank_trade":
            return f"{kind} {res[BANK_TRADES[arg][0]]}->{res[BANK_TRADES[arg][1]]}"
        if kind in ("play_monopoly", "discard"):
            return f"{kind} {res[arg]}"
        if kind == "move_robber":
            tile, victim = divmod(arg, self.num_agents)
            return f"{kind} tile {tile}" + (f" rob player +{victim}" if victim else "")
        if kind.startswith("build"):
            return f"{kind} {arg}"
        return kind

    # -------------------------------------------------------------------- reset

    @partial(jax.jit, static_argnums=(0,))
    def reset(self, key: PRNGKeyArray) -> Tuple[Observations, State]:
        k_board, k_first = jax.random.split(key)
        resource, number, port = B.random_layout(k_board, self.number_placement)
        first = jnp.int32(0)
        if self.random_first_player:
            first = jax.random.randint(k_first, (), 0, self.num_agents)
        state = self.initial_state(resource, number, port, first)
        return self.get_obs(state), state

    def initial_state(self, tile_resource, tile_number, port_type, first_player=0):
        """Empty board with a given layout."""
        P = self.num_agents
        i32 = partial(jnp.asarray, dtype=jnp.int32)
        first = i32(first_player)
        cards = jnp.zeros((P, 5), jnp.int32)
        return State(
            tile_resource=i32(tile_resource),
            tile_number=i32(tile_number),
            port_type=i32(port_type),
            robber=jnp.argmax(i32(tile_resource) == B.DESERT).astype(jnp.int32),
            node_owner=jnp.full(B.NUM_NODES, -1, jnp.int32),
            node_level=jnp.zeros(B.NUM_NODES, jnp.int32),
            edge_owner=jnp.full(B.NUM_EDGES, -1, jnp.int32),
            hands=cards,
            bank=jnp.full(5, BANK_SIZE, jnp.int32),
            dev_hand=cards,
            dev_new=cards,
            dev_played=cards,
            dev_deck=i32(DEV_DECK),
            road_length=jnp.zeros(P, jnp.int32),
            longest_road=i32(-1),
            largest_army=i32(-1),
            first_player=first,
            turn_player=first,
            acting_player=first,
            phase=i32(SETUP_SETTLEMENT),
            return_phase=i32(MAIN),
            setup_index=i32(0),
            setup_node=i32(0),
            dev_played_this_turn=jnp.bool_(False),
            free_roads=i32(0),
            to_discard=jnp.zeros(P, jnp.int32),
            turn=i32(0),
            last_kind=i32(KIND["noop"]),
            last_actor=first,
            last_dice=jnp.zeros(2, jnp.int32),
            last_gain=cards,
            last_victim=i32(-1),
            last_stolen=i32(-1),
            belief=jnp.zeros((P, self.belief_particles, P, 5), jnp.int32),
            belief_failed=jnp.zeros(P, bool),
            winner=i32(-1),
            done=jnp.bool_(False),
            step=i32(0),
        )

    # ------------------------------------------------------------------ queries

    def current_player(self, state: State) -> Int[Array, ""]:
        """Absolute seat of the player who has to act."""
        return state.acting_player

    def public_vp(self, state: State) -> Int[Array, "P"]:
        """Points everybody can see: all but unplayed victory point cards."""
        seats = jnp.arange(self.num_agents)
        pieces = ((state.node_owner == seats[:, None]) * state.node_level).sum(1)
        return (
            pieces
            + 2 * (seats == state.longest_road)
            + 2 * (seats == state.largest_army)
        )

    def total_vp(self, state: State) -> Int[Array, "P"]:
        return self.public_vp(state) + state.dev_hand[:, VICTORY_POINT]

    def trade_rates(self, state: State, player) -> Int[Array, "5"]:
        """Cards of each resource that the bank wants for one card."""
        at_port = (state.node_owner[jnp.asarray(B.PORT_NODES)] == player).any(1)
        generic = (at_port & (state.port_type == B.GENERIC_PORT)).any()
        special = (at_port[:, None] & (state.port_type[:, None] == jnp.arange(5))).any(
            0
        )
        return jnp.where(special, 2, jnp.where(generic, 3, 4))

    # -------------------------------------------------------------- legal moves

    def _free_nodes(self, state):
        """Nodes that obey the distance rule."""
        taken = jnp.append(state.node_owner >= 0, False)
        near = taken[jnp.asarray(B.NODE_NEIGHBORS)].any(1)
        return ~taken[:-1] & ~near

    def _touches_road(self, state, player):
        mine = jnp.append(state.edge_owner == player, False)
        return mine[jnp.asarray(B.NODE_EDGES)].any(1)

    def _road_spots(self, state, player):
        """Empty edges next to an own building or an own, unblocked road."""
        reach = (state.node_owner == player) | (
            self._touches_road(state, player) & (state.node_owner < 0)
        )
        return (state.edge_owner < 0) & reach[jnp.asarray(B.EDGE_NODES)].any(1)

    @partial(jax.jit, static_argnums=(0,))
    def legal_actions(self, state: State) -> Bool[Array, "num_actions"]:
        """Legal actions of the player who has to act. Only noop once done."""
        p, phase = state.acting_player, state.phase
        hand = state.hands[p]
        pays = lambda cost: (hand >= jnp.asarray(cost)).all()  # noqa: E731
        main, roll = phase == MAIN, phase == ROLL

        playable = (
            (state.dev_hand[p] > state.dev_new[p])
            & (main | roll)
            & ~state.dev_played_this_turn
        )
        levels = jnp.where(state.node_owner == p, state.node_level, 0)
        settlements, cities = (levels == 1).sum(), (levels == 2).sum()
        roads_left = (state.edge_owner == p).sum() < MAX_ROADS
        road_spots = self._road_spots(state, p) & roads_left
        setup_spots = (jnp.asarray(B.EDGE_NODES) == state.setup_node).any(1) & (
            state.edge_owner < 0
        )
        free_nodes = self._free_nodes(state)

        # Year of plenty takes two cards. Only if the bank cannot supply any
        # pair may a player take a single one, written as a pair of that card.
        want = jax.nn.one_hot(YOP_PAIRS, 5, dtype=jnp.int32).sum(1)
        pairs = (state.bank >= want).all(1)
        same = jnp.asarray(YOP_PAIRS[:, 0] == YOP_PAIRS[:, 1])
        single = same & (state.bank[YOP_PAIRS[:, 0]] >= 1) & ~pairs.any()

        give, get = BANK_TRADES[:, 0], BANK_TRADES[:, 1]
        rates = self.trade_rates(state, p)

        legal = {
            "roll": roll[None],
            "end_turn": main[None],
            "buy_dev": (main & pays(DEV_COST) & (state.dev_deck.sum() > 0))[None],
            "play_knight": playable[KNIGHT][None],
            "play_road_building": (playable[ROAD_BUILDING] & road_spots.any())[None],
            "play_year_of_plenty": playable[YEAR_OF_PLENTY] & (pairs | single),
            "play_monopoly": jnp.repeat(playable[MONOPOLY], 5),
            "bank_trade": main & (hand[give] >= rates[give]) & (state.bank[get] > 0),
            "discard": (phase == DISCARD) & (hand > 0),
            "move_robber": (phase == ROBBER) & self._robber_moves(state, p).reshape(-1),
            "build_road": jnp.where(
                phase == SETUP_ROAD,
                setup_spots,
                road_spots & ((main & pays(ROAD_COST)) | (phase == FREE_ROADS)),
            ),
            "build_settlement": free_nodes
            & (
                (phase == SETUP_SETTLEMENT)
                | (
                    main
                    & pays(SETTLEMENT_COST)
                    & (settlements < MAX_SETTLEMENTS)
                    & self._touches_road(state, p)
                )
            ),
            "build_city": main
            & pays(CITY_COST)
            & (cities < MAX_CITIES)
            & (levels == 1),
            "finish_trading": jnp.repeat(phase == TRADE, int(self.player_trading)),
            "noop": jnp.zeros(1, bool),
        }
        mask = jnp.concatenate([legal[k] for k in KINDS])
        return jnp.where(state.done, jnp.arange(self.num_actions) == self.noop, mask)

    def _robber_moves(self, state, player):
        """bool[19, P]: tile and relative victim. Robbing is compulsory."""
        P = self.num_agents
        victims = (player + jnp.arange(1, P)) % P
        owners = state.node_owner[jnp.asarray(B.TILE_NODES)]
        there = (owners[:, :, None] == victims).any(1)
        can_rob = there & (state.hands[victims].sum(1) > 0)
        nobody = ~can_rob.any(1, keepdims=True)
        moved = (jnp.arange(B.NUM_TILES) != state.robber)[:, None]
        return jnp.concatenate([nobody, can_rob], 1) & moved

    @partial(jax.jit, static_argnums=(0,))
    def get_legal_moves(self, state: State) -> Dict[str, Bool[Array, "..."]]:
        """Legal actions per agent. Everybody but the acting player has noop."""
        mask = self.legal_actions(state)
        noop = jnp.arange(self.num_actions) == self.noop
        return {
            a: jnp.where(state.acting_player == i, mask, noop)
            for i, a in enumerate(self.agents)
        }

    def get_avail_actions(self, state: State) -> Dict[str, Bool[Array, "..."]]:
        return self.get_legal_moves(state)

    # --------------------------------------------------------------------- step

    @partial(jax.jit, static_argnums=(0,))
    def step_env(
        self, key: PRNGKeyArray, state: State, actions: Actions
    ) -> Tuple[Observations, State, Rewards, Dones, Infos]:
        """One action by the acting player; other agents' actions are ignored.

        Does not reset. A finished game stays unchanged and gives zero reward.
        An illegal action changes nothing but the step count and is reported as
        `info["illegal"]`.
        """
        acts = jnp.stack([jnp.asarray(actions[a]) for a in self.agents])
        action = acts[state.acting_player]
        new, reward, illegal = self.play(key, state, action)
        rewards = {a: reward[i] for i, a in enumerate(self.agents)}
        dones = {a: new.done for a in self.agents}
        dones["__all__"] = new.done
        # One entry per agent, the shape the baseline scripts expect.
        ones = jnp.ones(self.num_agents, bool)
        info = {
            "won": new.winner == jnp.arange(self.num_agents),
            "truncated": ones & new.done & (new.winner < 0),
            "illegal": ones & illegal,
        }
        return self.get_obs(new), new, rewards, dones, info

    @partial(jax.jit, static_argnums=(0,))
    def play(self, key: PRNGKeyArray, state: State, action):
        """`step_env` without observations: (state, reward[P], illegal)."""
        k_chance, k_belief = jax.random.split(key)
        chance = self.sample_chance(k_chance, state, action)
        return self.play_with_chance(k_belief, state, action, chance)

    def play_with_chance(self, key, state: State, action, chance: Chance):
        """`play` with given dice and draws. `key` only drives the beliefs."""
        legal = self.legal_actions(state)[action]
        moved = self._apply(key, state, action, chance)
        new = jax.tree.map(lambda a, b: jnp.where(legal, a, b), moved, state)
        step = state.step + 1
        done = (new.winner >= 0) | (step >= self.max_steps)
        new = new.replace(step=step, done=done)
        # A finished game does not move at all.
        new = jax.tree.map(lambda a, b: jnp.where(state.done, a, b), state, new)

        won = (new.winner >= 0) & ~state.done
        seats = jnp.arange(self.num_agents)
        reward = won * jnp.where(
            seats == new.winner, self.win_reward, self.loss_reward
        ) + self.vp_reward * (self.public_vp(new) - self.public_vp(state))
        return new, reward.astype(jnp.float32), ~legal & ~state.done

    def sample_chance(self, key, state: State, action) -> Chance:
        """Draw the dice, the stolen card and the development card."""
        k_dice, k_steal, k_dev = jax.random.split(key, 3)
        victim = self._victim(state, action)
        pays = jnp.int32(1)
        if self.dice == "known":
            dice = jnp.asarray(KNOWN_ROLLS)[state.turn % len(KNOWN_ROLLS)]
        else:
            dice = jax.random.randint(k_dice, (2,), 1, 7)
        if self.dice == "double":
            pays = 2 * jax.random.bernoulli(jax.random.fold_in(k_dice, 1)).astype(int)
        return Chance(
            dice=dice,
            stolen=_draw(k_steal, state.hands[victim]),
            dev_card=_draw(k_dev, state.dev_deck),
            pays=pays,
        )

    def _victim(self, state, action):
        """Absolute seat robbed by a robber action (the actor if nobody)."""
        offset = jnp.asarray(self._action_arg)[action] % self.num_agents
        return (state.acting_player + offset) % self.num_agents

    def _apply(self, key, state: State, action, chance: Chance) -> State:
        """Apply a legal action."""
        kind = jnp.asarray(self._action_kind)[action]
        arg = jnp.asarray(self._action_arg)[action]
        p = state.acting_player

        s = state.replace(last_victim=jnp.int32(-1), last_stolen=jnp.int32(-1))
        handlers = [getattr(self, f"_do_{k}") for k in KINDS]
        s = jax.lax.switch(kind, handlers, s, arg, chance)

        # Only one player's road can change per action: a new road extends the
        # builder's, a new settlement can cut one opponent's.
        built_road = kind == KIND["build_road"]
        built_settlement = kind == KIND["build_settlement"]
        s = self._update_longest_road(s, p, arg, built_road, built_settlement)

        # You can only win during your own turn.
        in_play = s.setup_index >= 2 * self.num_agents
        t = s.turn_player
        won = in_play & (self.total_vp(s)[t] >= self.victory_points)

        stolen = jnp.where(s.last_victim >= 0, s.last_stolen, 0)
        moved = jax.nn.one_hot(stolen, 5, dtype=jnp.int32) * (s.last_victim >= 0)
        secret = jnp.zeros_like(s.hands).at[p].add(moved).at[s.last_victim].add(-moved)
        s = s.replace(
            winner=jnp.where(won, t, -1),
            last_kind=kind.astype(jnp.int32),
            last_actor=p,
            last_gain=s.hands - state.hands - secret,
        )
        if self.belief_particles:
            monopoly = jnp.where(kind == KIND["play_monopoly"], arg, -1)
            s = update_belief(key, s, monopoly)
        return s

    def _pay(self, s, cost):
        cost = jnp.asarray(cost)
        return s.replace(
            hands=s.hands.at[s.acting_player].add(-cost), bank=s.bank + cost
        )

    def _after_roll_phase(self):
        return TRADE if self.player_trading else MAIN

    def _do_noop(self, s, arg, chance):
        return s

    def _do_roll(self, s, arg, chance):
        P = self.num_agents
        total = chance.dice.sum()
        seven = total == 7

        # Production: buildings around each tile with this number.
        owner = s.node_owner[jnp.asarray(B.TILE_NODES)]
        level = s.node_level[jnp.asarray(B.TILE_NODES)]
        cards = ((owner == jnp.arange(P)[:, None, None]) * level).sum(2)  # [P, 19]
        active = (s.tile_number == total) & (jnp.arange(B.NUM_TILES) != s.robber)
        kinds = jax.nn.one_hot(s.tile_resource, 5, dtype=jnp.int32)
        gain = (cards * active) @ kinds * chance.pays  # [P, 5]
        short = gain.sum(0) > s.bank
        if self.bank_shortage == "official":
            alone = (gain > 0).sum(0) == 1
            gain = jnp.where(short & alone, jnp.minimum(gain, s.bank), gain)
            short = short & ~alone
        gain = jnp.where(short | seven, 0, gain).astype(jnp.int32)

        # On a seven, hands above 7 cards lose half, rounded down.
        size = s.hands.sum(1)
        discard = jnp.where(seven & (size > 7), size // 2, 0)
        s = s.replace(
            hands=s.hands + gain,
            bank=s.bank - gain.sum(0),
            to_discard=discard,
            last_dice=chance.dice.astype(jnp.int32),
            return_phase=jnp.int32(self._after_roll_phase()),
            phase=jnp.where(seven, DISCARD, self._after_roll_phase()),
        )
        after = self._next_discarder(s)
        return jax.tree.map(lambda a, b: jnp.where(seven, a, b), after, s)

    def _next_discarder(self, s):
        """Hand over to the next player who must discard, or to the robber."""
        order = (s.turn_player + jnp.arange(self.num_agents)) % self.num_agents
        waiting = s.to_discard[order] > 0
        any_left = waiting.any()
        return s.replace(
            acting_player=jnp.where(
                any_left, order[jnp.argmax(waiting)], s.turn_player
            ),
            phase=jnp.where(any_left, DISCARD, ROBBER),
        )

    def _do_discard(self, s, arg, chance):
        p = s.acting_player
        s = s.replace(
            hands=s.hands.at[p, arg].add(-1),
            bank=s.bank.at[arg].add(1),
            to_discard=s.to_discard.at[p].add(-1),
        )
        return self._next_discarder(s)

    def _do_move_robber(self, s, arg, chance):
        P, p = self.num_agents, s.acting_player
        tile, offset = arg // P, arg % P
        victim = (p + offset) % P
        robs = offset > 0
        card = jax.nn.one_hot(chance.stolen, 5, dtype=jnp.int32) * robs
        return s.replace(
            robber=tile.astype(jnp.int32),
            hands=s.hands.at[victim].add(-card).at[p].add(card),
            last_victim=jnp.where(robs, victim, -1).astype(jnp.int32),
            last_stolen=jnp.where(robs, chance.stolen, -1).astype(jnp.int32),
            phase=s.return_phase,
        )

    def _do_finish_trading(self, s, arg, chance):
        return s.replace(phase=jnp.int32(MAIN))

    def _do_end_turn(self, s, arg, chance):
        nxt = (s.turn_player + 1) % self.num_agents
        return s.replace(
            turn_player=nxt,
            acting_player=nxt,
            phase=jnp.int32(ROLL),
            dev_new=jnp.zeros_like(s.dev_new),
            dev_played_this_turn=jnp.bool_(False),
            turn=s.turn + 1,
        )

    def _do_buy_dev(self, s, arg, chance):
        p, card = s.acting_player, chance.dev_card
        return self._pay(s, DEV_COST).replace(
            dev_deck=s.dev_deck.at[card].add(-1),
            dev_hand=s.dev_hand.at[p, card].add(1),
            dev_new=s.dev_new.at[p, card].add(1),
        )

    def _use_dev(self, s, card):
        p = s.acting_player
        return s.replace(
            dev_hand=s.dev_hand.at[p, card].add(-1),
            dev_played=s.dev_played.at[p, card].add(1),
            dev_played_this_turn=jnp.bool_(True),
        )

    def _do_play_knight(self, s, arg, chance):
        p = s.acting_player
        s = self._use_dev(s, KNIGHT)
        army = s.dev_played[:, KNIGHT]
        to_beat = jnp.where(s.largest_army >= 0, army[s.largest_army], 2)
        return s.replace(
            # The holder never beats their own count, so nothing changes then.
            largest_army=jnp.where(army[p] > to_beat, p, s.largest_army),
            return_phase=s.phase,
            phase=jnp.int32(ROBBER),
        )

    def _do_play_road_building(self, s, arg, chance):
        s = self._use_dev(s, ROAD_BUILDING)
        return s.replace(
            free_roads=jnp.int32(2), return_phase=s.phase, phase=jnp.int32(FREE_ROADS)
        )

    def _do_play_year_of_plenty(self, s, arg, chance):
        s = self._use_dev(s, YEAR_OF_PLENTY)
        want = jax.nn.one_hot(jnp.asarray(YOP_PAIRS)[arg], 5, dtype=jnp.int32).sum(0)
        got = jnp.minimum(want, s.bank)
        return s.replace(hands=s.hands.at[s.acting_player].add(got), bank=s.bank - got)

    def _do_play_monopoly(self, s, arg, chance):
        s = self._use_dev(s, MONOPOLY)
        column = jnp.zeros(self.num_agents, jnp.int32)
        column = column.at[s.acting_player].set(s.hands[:, arg].sum())
        return s.replace(hands=s.hands.at[:, arg].set(column))

    def _do_bank_trade(self, s, arg, chance):
        give, get = jnp.asarray(BANK_TRADES)[arg]
        rate = self.trade_rates(s, s.acting_player)[give]
        return self._pay(s, jnp.zeros(5, jnp.int32).at[give].set(rate).at[get].set(-1))

    def _do_build_city(self, s, arg, chance):
        return self._pay(s, CITY_COST).replace(node_level=s.node_level.at[arg].set(2))

    def _do_build_settlement(self, s, arg, chance):
        P, p = self.num_agents, s.acting_player
        setup = s.phase == SETUP_SETTLEMENT
        # The second setup settlement collects one card per neighbouring tile.
        kinds = jnp.append(s.tile_resource, B.DESERT)[jnp.asarray(B.NODE_TILES)[arg]]
        start = jax.nn.one_hot(kinds, 5, dtype=jnp.int32).sum(0) * (s.setup_index >= P)
        cost = jnp.where(setup, -start, jnp.asarray(SETTLEMENT_COST))
        return self._pay(s, cost).replace(
            node_owner=s.node_owner.at[arg].set(p),
            node_level=s.node_level.at[arg].set(1),
            setup_node=jnp.where(setup, arg, s.setup_node).astype(jnp.int32),
            phase=jnp.where(setup, SETUP_ROAD, s.phase),
        )

    def _do_build_road(self, s, arg, chance):
        P, p = self.num_agents, s.acting_player
        setup, free = s.phase == SETUP_ROAD, s.phase == FREE_ROADS
        s = self._pay(s, jnp.where(setup | free, 0, jnp.asarray(ROAD_COST)))
        s = s.replace(edge_owner=s.edge_owner.at[arg].set(p))

        # Setup order: once around, then back again (0 1 2 2 1 0).
        index = s.setup_index + setup
        offset = jnp.where(index < P, index, 2 * P - 1 - index)
        setup_over = index >= 2 * P
        nxt = (s.first_player + jnp.where(setup_over, 0, offset)) % P
        setup_phase = jnp.where(setup_over, ROLL, SETUP_SETTLEMENT)

        # Free roads end early when no road can be placed any more.
        left = s.free_roads - free
        can_build = self._road_spots(s, p).any() & (
            (s.edge_owner == p).sum() < MAX_ROADS
        )
        left = jnp.where(free & can_build, left, 0)
        free_phase = jnp.where(left > 0, FREE_ROADS, s.return_phase)
        return s.replace(
            setup_index=index.astype(jnp.int32),
            turn_player=jnp.where(setup, nxt, s.turn_player),
            acting_player=jnp.where(setup, nxt, p),
            free_roads=left.astype(jnp.int32),
            phase=jnp.where(setup, setup_phase, jnp.where(free, free_phase, s.phase)),
        )

    def _update_longest_road(self, s, p, arg, built_road, built_settlement):
        # A settlement cuts a road when two roads of one opponent meet there.
        around = jnp.append(s.edge_owner, -1)[jnp.asarray(B.NODE_EDGES)]
        around = around[jnp.where(built_settlement, arg, 0)]
        counts = (around[:, None] == jnp.arange(self.num_agents)).sum(0)
        counts = counts.at[p].set(0)
        cut = built_settlement & (counts.max() >= 2)
        who = jnp.where(built_road, p, jnp.argmax(counts))
        needed = built_road | cut
        length = longest_road(
            s.edge_owner == who, blocked_nodes(s.node_owner, who), needed
        )
        lengths = jnp.where(needed, s.road_length.at[who].set(length), s.road_length)

        # The holder keeps the bonus on a tie. If the holder loses it, it goes to
        # the single longest road of at least 5, or to nobody on a tie.
        best = lengths.max()
        leads = lengths == best
        keeps = (s.longest_road >= 0) & leads[s.longest_road]
        alone = leads.sum() == 1
        holder = jnp.where(
            best < 5,
            -1,
            jnp.where(keeps, s.longest_road, jnp.where(alone, jnp.argmax(leads), -1)),
        )
        return s.replace(road_length=lengths, longest_road=holder.astype(jnp.int32))

    # ------------------------------------------------------------- observations

    def _build_obs_layout(self):
        """Name the parts of the observation; see `obs_slices`."""
        P = self.num_agents
        sizes = {
            "tile_resource": 19 * 6,
            "tile_number": 19 * 10,
            "robber": 19,
            "ports": 9 * 6,
            "settlements": 54 * P,
            "cities": 54 * P,
            "roads": 72 * P,
            "own_hand": 5,
            "own_dev": 5,
            "own_dev_new": 5,
            "own_vp": 1,
            "players": P * len(PLAYER_FEATURES),
            "bank_available": 5,
            "bank_counts": 5,
            "deck_size": 1,
            "phase": NUM_PHASES,
            "turn_info": 4,
            # The last public event. Leave these out for a position-only model.
            "last_kind": len(KINDS),
            "last_actor": P,
            "last_dice": 12,
            "last_gain": P * 5,
            "last_victim": P,
            "last_stolen": 5,
        }
        hidden = {
            "other_hands": (P - 1) * 5,
            "other_dev": (P - 1) * 5,
            "other_dev_new": (P - 1) * 5,
            "true_bank": 5,
            "deck": 5,
        }
        if self.dice == "known":
            sizes["roll_order"] = len(KNOWN_ROLLS)
        if self.open_cards:
            sizes |= {f"open_{name}": n for name, n in hidden.items()}
        self.obs_slices, start = {}, 0
        for name, n in sizes.items():
            self.obs_slices[name] = slice(start, start + n)
            start += n
        self.obs_size = start
        self.full_obs_slices = dict(self.obs_slices)
        for name, n in hidden.items():
            self.full_obs_slices[name] = slice(start, start + n)
            start += n
        self.full_obs_size = start

    def observe(self, state: State, player) -> Array:
        """What `player` (absolute seat) can see, as float32[obs_size]."""
        P = self.num_agents
        rel = lambda seat: jnp.where(seat >= 0, (seat - player) % P, -1)  # noqa: E731
        roll = lambda x: jnp.roll(x, -player, axis=0)  # noqa: E731
        hot = jax.nn.one_hot  # all zero for -1
        s = state

        node_owner = hot(rel(s.node_owner), P)
        number_slot = jnp.where(s.tile_number > 7, s.tile_number - 3, s.tile_number - 2)
        levels = (s.node_owner == jnp.arange(P)[:, None]) * s.node_level
        seats = jnp.arange(P)
        features = {
            "cards": s.hands.sum(1) / 10,
            "dev_cards": s.dev_hand.sum(1) / 5,
            "dev_cards_new": s.dev_new.sum(1) / 5,
            "knights": s.dev_played[:, KNIGHT] / 5,
            "year_of_plenty": s.dev_played[:, YEAR_OF_PLENTY] / 2,
            "monopoly": s.dev_played[:, MONOPOLY] / 2,
            "road_building": s.dev_played[:, ROAD_BUILDING] / 2,
            "roads_left": 1 - (s.edge_owner == seats[:, None]).sum(1) / MAX_ROADS,
            "settlements_left": 1 - (levels == 1).sum(1) / MAX_SETTLEMENTS,
            "cities_left": 1 - (levels == 2).sum(1) / MAX_CITIES,
            "public_vp": self.public_vp(s) / 10,
            "road_length": s.road_length / MAX_ROADS,
            "has_longest_road": s.longest_road == seats,
            "has_largest_army": s.largest_army == seats,
            "to_discard": s.to_discard / 5,
            "is_turn": s.turn_player == seats,
            "is_acting": s.acting_player == seats,
            "went_first": s.first_player == seats,
        }
        players = jnp.stack(
            [features[f].astype(jnp.float32) for f in PLAYER_FEATURES], 1
        )
        robbery = (s.last_actor == player) | (s.last_victim == player)
        parts = {
            "tile_resource": hot(s.tile_resource, 6),
            "tile_number": hot(jnp.where(s.tile_number > 0, number_slot, -1), 10),
            "robber": hot(s.robber, 19),
            "ports": hot(s.port_type, 6),
            "settlements": node_owner * (s.node_level == 1)[:, None],
            "cities": node_owner * (s.node_level == 2)[:, None],
            "roads": hot(rel(s.edge_owner), P),
            "own_hand": s.hands[player] / 5,
            "own_dev": s.dev_hand[player] / 2,
            "own_dev_new": s.dev_new[player] / 2,
            "own_vp": self.total_vp(s)[player] / 10,
            "players": roll(players),
            "bank_available": s.bank > 0,
            # Zero when hidden, so that the layout does not depend on the setting.
            "bank_counts": s.bank / BANK_SIZE * self.show_bank_counts,
            "deck_size": s.dev_deck.sum() / 25,
            "phase": hot(s.phase, NUM_PHASES),
            "turn_info": jnp.stack(
                [
                    s.dev_played_this_turn,
                    s.free_roads / 2,
                    s.turn / 100,
                    self.victory_points / 10,
                ]
            ),
            "last_kind": hot(s.last_kind, len(KINDS)),
            "last_actor": hot(rel(s.last_actor), P),
            "last_dice": hot(s.last_dice - 1, 6),
            "last_gain": roll(s.last_gain) / 5,
            "last_victim": hot(rel(s.last_victim), P),
            "last_stolen": hot(jnp.where(robbery, s.last_stolen, -1), 5),
        }
        if self.dice == "known":
            # which roll comes next, or was made this turn (`phase` tells)
            parts["roll_order"] = hot(s.turn % len(KNOWN_ROLLS), len(KNOWN_ROLLS))
        if self.open_cards:
            for name, x in self._hidden_cards(s, player).items():
                parts[f"open_{name}"] = x
        return jnp.concatenate(
            [jnp.ravel(parts[k]).astype(jnp.float32) for k in self.obs_slices]
        )

    def _hidden_cards(self, state: State, player) -> dict:
        """What `player` cannot see, unless the cards are open."""
        others = lambda x: jnp.roll(x, -player, axis=0)[1:].ravel()  # noqa: E731
        return {
            "other_hands": others(state.hands) / 5,
            "other_dev": others(state.dev_hand) / 2,
            "other_dev_new": others(state.dev_new) / 2,
            "true_bank": state.bank / BANK_SIZE,
            "deck": state.dev_deck / jnp.asarray(DEV_DECK),
        }

    def observe_full(self, state: State, player) -> Array:
        """`observe` followed by everything that is hidden from `player`."""
        hidden = self._hidden_cards(state, player).values()
        hidden = [h.astype(jnp.float32) for h in hidden]
        return jnp.concatenate([self.observe(state, player), *hidden])

    @partial(jax.jit, static_argnums=(0,))
    def get_obs(self, state: State) -> Observations:
        obs = jax.vmap(self.observe, (None, 0))(state, jnp.arange(self.num_agents))
        return {a: obs[i] for i, a in enumerate(self.agents)}

    @partial(jax.jit, static_argnums=(0,))
    def get_full_obs(self, state: State) -> Observations:
        """Per agent: the own view followed by all hidden cards."""
        obs = jax.vmap(self.observe_full, (None, 0))(state, jnp.arange(self.num_agents))
        return {a: obs[i] for i, a in enumerate(self.agents)}

    # -------------------------------------------------------------- hidden cards

    @partial(jax.jit, static_argnums=(0,))
    def resample_hidden(
        self, key: PRNGKeyArray, state: State, player
    ) -> Tuple[State, Bool[Array, ""]]:
        """Redraw what `player` cannot know: (state, ok).

        See `belief.resample_hidden`.
        """
        if self.open_cards:
            return state, jnp.bool_(True)
        return resample_hidden(self, key, state, player)


PLAYER_FEATURES = (
    "cards",
    "dev_cards",
    "dev_cards_new",
    "knights",
    "year_of_plenty",
    "monopoly",
    "road_building",
    "roads_left",
    "settlements_left",
    "cities_left",
    "public_vp",
    "road_length",
    "has_longest_road",
    "has_largest_army",
    "to_discard",
    "is_turn",
    "is_acting",
    "went_first",
)


def save_state(path, env: Catan, state: State) -> None:
    """Save one state, or a batch of them, with the settings of its game."""
    arrays = {k: np.asarray(v) for k, v in vars(state).items()}
    np.savez_compressed(path, __config__=json.dumps(env.config()), **arrays)


def load_state(path) -> Tuple[Catan, State]:
    """Load what `save_state` wrote. `path` must include the .npz ending."""
    with np.load(path) as data:
        env = Catan(**json.loads(str(data["__config__"])))
        state = State(**{k: jnp.asarray(data[k]) for k in data if k != "__config__"})
    return env, state
