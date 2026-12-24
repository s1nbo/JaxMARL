"""Play the same games here and in Catanatron and compare after every action.

Needs `pip install git+https://github.com/bcollazo/catanatron`; skipped
otherwise. Catanatron is only used as a reference, no code is taken from it.

Both games get the same board, actions, dice, stolen cards and development
cards. After each action we compare the legal actions and the whole state.

Known differences, all of which follow the official rules here:
- Bank shortage: Catanatron pays nobody. We test with `bank_shortage="none"`.
- Discarding starts with the player who rolled; Catanatron starts with seat 0.
  The result is the same, so we compare once everybody has discarded.
- After a road was cut, Catanatron lets its owner build on past an opponent's
  building. We leave such roads out after checking that this is the reason.
- Longest road: Catanatron miscounts some roads that end at an opponent's
  building, does not shorten a road that a settlement blocks in some cases, and
  gives the bonus to a road shorter than 5, or to one of several tied roads,
  after a road is cut. When the two disagree, our lengths and bonus are checked
  against the independent search in `test_roads.py` and the game stops there.
"""

import os
import random

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxmarl.environments.catan import Catan, Chance
from jaxmarl.environments.catan import board as B
from jaxmarl.environments.catan import catan as C

from .test_roads import trails_per_length

pytest.importorskip("catanatron")
from catanatron.game import Game  # noqa: E402
from catanatron.models.enums import (  # noqa: E402
    DEVELOPMENT_CARDS,
    RESOURCES,
    ActionPrompt,
    ActionRecord,
    ActionType,
)
from catanatron.models.map import (  # noqa: E402
    BASE_MAP_TEMPLATE,
    CatanMap,
    initialize_tiles,
)
from catanatron.models.player import Color, SimplePlayer  # noqa: E402

COLORS = [Color.RED, Color.BLUE, Color.WHITE, Color.ORANGE]
# Corner i lies between directions i and i+1 (E, NE, NW, W, SW, SE).
CORNERS = ["NORTHEAST", "NORTH", "NORTHWEST", "SOUTHWEST", "SOUTH", "SOUTHEAST"]
PROMPTS = {
    C.SETUP_SETTLEMENT: ActionPrompt.BUILD_INITIAL_SETTLEMENT,
    C.SETUP_ROAD: ActionPrompt.BUILD_INITIAL_ROAD,
    C.ROLL: ActionPrompt.PLAY_TURN,
    C.MAIN: ActionPrompt.PLAY_TURN,
    C.FREE_ROADS: ActionPrompt.PLAY_TURN,
    C.ROBBER: ActionPrompt.MOVE_ROBBER,
    C.DISCARD: ActionPrompt.DISCARD,
}


class Pair:
    """One game in both engines."""

    def __init__(self, env, fns, state, target):
        self.env, self.fns = env, fns
        P = self.P = env.num_agents
        land = [c for c, t in BASE_MAP_TEMPLATE.topology.items() if type(t) is type]
        land = [c for c in land if c in B.TILE_COORDS]
        ours = [B.TILE_COORDS.index(c) for c in land]
        res = [RESOURCES[r] if r < 5 else None for r in state.tile_resource[ours]]
        nums = [int(n) for n in state.tile_number[ours] if n > 0]

        def ports_in_order(resources):
            tiles = initialize_tiles(
                BASE_MAP_TEMPLATE, nums[::-1], resources[::-1], res[::-1], "random"
            )
            return CatanMap.from_tiles(tiles)

        # Find which of our ports each of theirs is, using any port cards.
        probe = ports_in_order([None] * 9)
        self.node = {}
        for coord, tile in probe.land_tiles.items():
            for ref, n in tile.nodes.items():
                i = CORNERS.index(ref.name)
                self.node[n] = int(B.TILE_NODES[B.TILE_COORDS.index(coord)][i])
        assert sorted(self.node.values()) == list(range(54))
        pairs = [frozenset(map(int, p)) for p in B.PORT_NODES]
        from catanatron.models.map import PORT_DIRECTION_TO_NODEREFS as REFS

        cards = []
        for i in range(9):
            port = probe.ports_by_id[i]
            here = frozenset(self.node[port.nodes[r]] for r in REFS[port.direction])
            kind = int(state.port_type[pairs.index(here)])  # fails if misplaced
            cards.append(RESOURCES[kind] if kind < 5 else None)
        board = ports_in_order(cards)
        for coord, tile in board.land_tiles.items():
            t = B.TILE_COORDS.index(coord)
            assert (tile.number or 0) == state.tile_number[t]

        players = [SimplePlayer(c) for c in COLORS[:P]]
        for seed in range(1000):  # their seating is random; find seat 0 first, etc.
            self.game = Game(players, seed=seed, catan_map=board, vps_to_win=target)
            if list(self.game.state.colors) == COLORS[:P]:
                break
        self.edge = {tuple(sorted(map(int, e))): i for i, e in enumerate(B.EDGE_NODES)}
        self.state = state

    def edge_of(self, e):
        return self.edge[tuple(sorted(self.node[n] for n in e))]

    def to_ours(self, a):
        """Our action index for one of Catanatron's actions."""
        env, kind, v = self.env, a.action_type, a.value
        seat = COLORS.index(a.color)
        T = ActionType
        simple = {
            T.ROLL: "roll",
            T.END_TURN: "end_turn",
            T.BUY_DEVELOPMENT_CARD: "buy_dev",
            T.PLAY_KNIGHT_CARD: "play_knight",
            T.PLAY_ROAD_BUILDING: "play_road_building",
        }
        if kind in simple:
            return env.action_id(simple[kind])
        if kind == T.BUILD_ROAD:
            return env.action_id("build_road", self.edge_of(v))
        if kind == T.BUILD_SETTLEMENT:
            return env.action_id("build_settlement", self.node[v])
        if kind == T.BUILD_CITY:
            return env.action_id("build_city", self.node[v])
        if kind == T.PLAY_MONOPOLY:
            return env.action_id("play_monopoly", RESOURCES.index(v))
        if kind == T.DISCARD_RESOURCE:
            return env.action_id("discard", RESOURCES.index(v))
        if kind == T.PLAY_YEAR_OF_PLENTY:
            if len(v) == 1:
                return None  # one card although two are available, see below
            pair = sorted(RESOURCES.index(r) for r in v)
            i = int(np.flatnonzero((C.YOP_PAIRS == pair).all(1))[0])
            return env.action_id("play_year_of_plenty", i)
        if kind == T.MARITIME_TRADE:
            pair = [RESOURCES.index(v[0]), RESOURCES.index(v[4])]
            i = int(np.flatnonzero((C.BANK_TRADES == pair).all(1))[0])
            return env.action_id("bank_trade", i)
        if kind == T.MOVE_ROBBER:
            coord, color = v
            who = 0 if color is None else (COLORS.index(color) - seat) % self.P
            tile = B.TILE_COORDS.index(coord)
            return env.action_id("move_robber", tile * self.P + who)
        raise AssertionError(kind)

    def legal(self):
        """Check that both allow the same actions; return {ours: theirs}."""
        theirs = {self.to_ours(a): a for a in self.game.playable_actions}
        theirs.pop(None, None)
        ours = set(np.flatnonzero(self.fns["legal"](self.state)).tolist())
        for a in set(theirs) - ours:
            if self.blocked_road(a) or (
                self.env.action_name(a) == "play_road_building"
                and self.only_blocked_roads()
            ):
                del theirs[a]
        assert ours == set(theirs), [
            self.env.action_name(i) for i in ours ^ set(theirs)
        ]
        return theirs

    def blocked_road(self, action):
        """Whether this is a road that could only continue through an opponent."""
        s, p = self.state, int(self.state.acting_player)
        if C.KINDS[self.env._action_kind[action]] != "build_road":
            return False
        for n in B.EDGE_NODES[self.env._action_arg[action]]:
            roads = [e for e in B.NODE_EDGES[n] if e < 72 and s.edge_owner[e] == p]
            if s.node_owner[n] == p or (roads and s.node_owner[n] == -1):
                return False
        return True

    def only_blocked_roads(self):
        color = self.game.state.current_color()
        edges = self.game.state.board.buildable_edges(color)
        ids = [self.env.action_id("build_road", self.edge_of(e)) for e in edges]
        return all(self.blocked_road(a) for a in ids)

    def step(self, action, theirs, chance):
        """Apply to both. `theirs` is None while discards are being collected."""
        self.state, _, illegal = self.fns["play"](
            jax.random.key(0), self.state, action, chance
        )
        assert not illegal
        self.state = jax.tree.map(np.asarray, self.state)
        if theirs is not None:
            kind = theirs.action_type
            result = None
            if kind == ActionType.ROLL:
                result = tuple(int(d) for d in chance.dice)
            elif kind == ActionType.MOVE_ROBBER and theirs.value[1] is not None:
                result = RESOURCES[int(chance.stolen)]
            elif kind == ActionType.BUY_DEVELOPMENT_CARD:
                result = DEVELOPMENT_CARDS[int(chance.dev_card)]
            record = None if result is None else ActionRecord(theirs, result)
            self.game.execute(theirs, action_record=record)

    def compare(self):
        """Compare states. Returns False if only the longest road differs."""
        s, them = self.state, self.game.state
        ps = them.player_state
        for i in range(self.P):
            get = lambda name: ps[f"P{i}_{name}"]  # noqa: E731, B023
            hand = [get(f"{r}_IN_HAND") for r in RESOURCES]
            dev = [get(f"{d}_IN_HAND") for d in DEVELOPMENT_CARDS]
            used = [get(f"PLAYED_{d}") for d in DEVELOPMENT_CARDS]
            assert s.hands[i].tolist() == hand
            assert s.dev_hand[i].tolist() == dev
            assert s.dev_played[i].tolist() == used
            assert get("HAS_ARMY") == (s.largest_army == i)
            assert get("ROADS_AVAILABLE") == 15 - (s.edge_owner == i).sum()
        assert s.bank.tolist() == them.resource_freqdeck
        deck = [them.development_listdeck.count(d) for d in DEVELOPMENT_CARDS]
        assert s.dev_deck.tolist() == deck
        owner, level = np.full(54, -1), np.zeros(54)
        for n, (color, kind) in them.board.buildings.items():
            owner[self.node[n]] = COLORS.index(color)
            level[self.node[n]] = 1 if kind == "SETTLEMENT" else 2
        np.testing.assert_array_equal(s.node_owner, owner)
        np.testing.assert_array_equal(s.node_level, level)
        roads = np.full(72, -1)
        for e, color in them.board.roads.items():
            roads[self.edge_of(e)] = COLORS.index(color)
        np.testing.assert_array_equal(s.edge_owner, roads)
        assert B.TILE_COORDS[int(s.robber)] == them.board.robber_coordinate
        assert s.acting_player == them.current_player_index
        assert s.turn_player == them.current_turn_index
        assert PROMPTS[int(s.phase)] == them.current_prompt
        assert (s.phase == C.FREE_ROADS) == them.is_road_building

        holder = [i for i in range(self.P) if ps[f"P{i}_HAS_ROAD"]]
        if holder != [i for i in range(self.P) if s.longest_road == i]:
            return False
        total = np.asarray(self.env.total_vp(s))
        assert total.tolist() == [
            ps[f"P{i}_ACTUAL_VICTORY_POINTS"] for i in range(self.P)
        ]
        winner = self.game.winning_color()
        assert (s.winner >= 0) == (winner is not None)
        return True

    def check_roads(self, previous_holder):
        """Our road lengths and bonus against brute force and the rules."""
        s, lengths = self.state, []
        for i in range(self.P):
            mine = set(np.flatnonzero(s.edge_owner == i).tolist())
            blocked = np.flatnonzero((s.node_owner >= 0) & (s.node_owner != i))
            lengths.append(max(trails_per_length(mine, set(blocked)), default=0))
        assert s.road_length.tolist() == lengths
        best = max(lengths)
        leaders = [i for i in range(self.P) if lengths[i] == best]
        if best < 5:
            expected = -1
        elif previous_holder in leaders:
            expected = previous_holder
        else:
            expected = leaders[0] if len(leaders) == 1 else -1
        assert s.longest_road == expected


def choose(rng, env, legal, style):
    """Random actions, tilted towards building so that games get finished."""
    actions = sorted(legal)
    if style == "random":
        return rng.choice(actions)
    kinds = [C.KINDS[env._action_kind[a]] for a in actions]
    weight = {
        "build_city": 50,
        "build_settlement": 50,
        "buy_dev": 8,
        "build_road": 2,
        "bank_trade": 0.5,
        "end_turn": 4,
    }
    if style == "roads":
        weight |= {"build_road": 40, "buy_dev": 3}
    return rng.choices(actions, [weight.get(k, 3) for k in kinds])[0]


def play_game(env, fns, seed, stats):
    rng = random.Random(seed)
    style = ("random", "build", "roads")[seed % 3]
    state = jax.tree.map(np.asarray, fns["reset"](jax.random.key(seed))[1])
    pair = Pair(env, fns, state, env.victory_points)
    waiting = []
    for _ in range(4000):
        s = pair.state
        if s.phase == C.DISCARD:
            # Collect everybody's discards, then replay them in seat order.
            legal = np.flatnonzero(fns["legal"](s)).tolist()
            action, theirs = rng.choice(legal), None
            waiting.append((int(s.acting_player), int(env._action_arg[action])))
        else:
            legal = pair.legal()
            action = choose(rng, env, legal, style)
            theirs = legal[action]
        victim = int(env._victim(s, action))
        hand = [r for r in range(5) for _ in range(s.hands[victim][r])]
        deck = [d for d in range(5) for _ in range(s.dev_deck[d])]
        chance = Chance(
            np.array([rng.randint(1, 6), rng.randint(1, 6)], np.int32),
            np.int32(rng.choice(hand or [0])),
            np.int32(rng.choice(deck or [0])),
        )
        holder = int(s.longest_road)
        kind = C.KINDS[env._action_kind[action]]
        stats[kind] = stats.get(kind, 0) + 1
        pair.step(action, theirs, chance)
        if pair.state.phase == C.DISCARD:
            continue
        if waiting:
            for seat, card in sorted(waiting):
                kind = ActionType.DISCARD_RESOURCE
                theirs = [
                    a for a in pair.game.playable_actions if a.value == RESOURCES[card]
                ]
                assert theirs[0].color == COLORS[seat] and theirs[0].action_type == kind
                pair.game.execute(theirs[0])
            waiting = []
        if pair.game.state.is_road_building and pair.state.phase != C.FREE_ROADS:
            # They offer another free road, but only past an opponent's building.
            assert pair.only_blocked_roads()
            return "free road differs"
        same = pair.compare()
        if kind in ("build_road", "build_settlement") or not same:
            pair.check_roads(holder)
        if not same:
            return "longest road differs"
        if pair.state.done:
            return "finished"
    return "cut off"


@pytest.mark.parametrize("num_agents", [2, 3, 4])
def test_same_games(num_agents):
    """CATAN_GAMES sets the number of games per player count, CATAN_SEED the first."""
    env = Catan(
        num_agents=num_agents,
        bank_shortage="none",
        random_first_player=False,
        max_steps=100_000,
    )
    fns = {
        "reset": env.reset,
        "legal": jax.jit(env.legal_actions),
        "play": jax.jit(env.play_with_chance),
    }
    stats, ends = {}, {}
    games = int(os.environ.get("CATAN_GAMES", 6))
    first = int(os.environ.get("CATAN_SEED", 0))
    for seed in range(first, first + games):
        try:
            end = play_game(env, fns, seed, stats)
        except AssertionError as error:
            raise AssertionError(f"seed {seed}") from error
        ends[end] = ends.get(end, 0) + 1
    print(f"\n{num_agents} players: {ends}, {sum(stats.values())} actions: {stats}")
    assert ends.get("finished", 0) > games / 2
