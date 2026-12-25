"""Play the same 4-player games here and in fastCatan, comparing every action.

Needs `pip install fastcatan` (https://github.com/s1nbo/fastcatan, MIT);
skipped otherwise. fastCatan is a second, independent rules reference besides
Catanatron. It always has four players.

fastCatan deals the board and draws the dice, stolen cards and development
cards; we read them off its state and feed them to our engine. After each
action we compare the legal actions and the whole state, with no exceptions
for longest roads or bank shortages.

Differences in how the games are written down, not in the rules:
- Moving the robber and choosing the victim are two actions there, one here.
- Year of plenty lists ordered pairs there, unordered pairs here.
- Player trading is part of its main phase. We leave those actions out.

One difference in the rules: if the bank cannot supply any pair, our year of
plenty may take a single card, while fastCatan does not let the card be played.
"""

import os
import random

import jax
import numpy as np
import pytest

from jaxmarl.environments.catan import Catan, Chance
from jaxmarl.environments.catan import board as B
from jaxmarl.environments.catan import catan as C

from .random_play import choose

fastcatan = pytest.importorskip("fastcatan")

# Our codes, listed in fastCatan's order (brick, wood, sheep, wheat, ore, and
# desert or generic port; knight, victory point, road building, plenty, monopoly).
RESOURCE = [B.BRICK, B.WOOD, B.SHEEP, B.WHEAT, B.ORE, 5]
DEV = [C.KNIGHT, C.VICTORY_POINT, C.ROAD_BUILDING, C.YEAR_OF_PLENTY, C.MONOPOLY]
# Where fastCatan's corners of a tile (top row, bottom row) are in our order.
CORNERS = [2, 1, 0, 3, 4, 5]

# First index of each kind of fastCatan action.
SETTLE, CITY, ROAD, ROLL, END, DISCARD, ROBBER = 0, 54, 108, 180, 181, 182, 187
STEAL, TRADE, BUY, KNIGHT, ROADS, PLENTY, MONOPOLY = 206, 210, 235, 236, 237, 238, 263
PLAYER_TRADE = 268

NO_FLAG, FLAG_DISCARD, FLAG_ROBBER, FLAG_STEAL, FLAG_ROADS = 0, 1, 2, 3, 6


def match_boards():
    """Our tile, node, edge and port for each of fastCatan's."""
    topology = fastcatan.topology()
    # Its tiles run row by row from the top left, rows of 3, 4, 5, 4 and 3.
    cells = [(x, -x - z, z) for z in range(-2, 3) for x in range(-2, 3)]
    cells = [c for c in cells if abs(c[1]) <= 2]
    tile = [B.TILE_COORDS.index(c) for c in cells]
    node = np.full(54, -1)
    for t, corners in zip(tile, topology["hex_nodes"]):
        for i, n in zip(CORNERS, corners):
            assert node[n] in (-1, B.TILE_NODES[t][i])
            node[n] = B.TILE_NODES[t][i]
    assert sorted(node) == list(range(54))

    def lookup(ours, theirs):
        ours = [frozenset(map(int, pair)) for pair in ours]
        return [ours.index(frozenset(int(node[n]) for n in pair)) for pair in theirs]

    edge = lookup(B.EDGE_NODES, topology["edge_nodes"])
    port = lookup(B.PORT_NODES, topology["port_nodes"])
    assert sorted(edge) == list(range(72)) and sorted(port) == list(range(9))
    return tile, node.tolist(), edge, port


class Pair:
    """One game in both engines."""

    def __init__(self, env, fns, seed):
        self.env, self.fns = env, fns
        self.tile, self.node, self.edge, self.port = match_boards()
        self.game = fastcatan.Env()
        self.game.reset(seed)
        self.other = fastcatan.Env()  # scratch copy for looking ahead
        self.other.reset(seed)
        resource, number, port = (np.zeros(n, np.int32) for n in (19, 19, 9))
        for h, t in enumerate(self.tile):
            resource[t] = RESOURCE[self.game.hex_resource(h)]
            number[t] = self.game.hex_number(h)
        for p, ours in enumerate(self.port):
            port[ours] = RESOURCE[self.game.port_type(p)]
        first = self.game.start_player
        self.state = env.initial_state(resource, number, port, first)
        self.state = jax.tree.map(np.asarray, self.state)

    def hands(self, game):
        """Resource cards per seat, in our order."""
        hands = np.zeros((4, 5), int)
        for i in range(4):
            for r in range(5):
                hands[i, RESOURCE[r]] = game.player_resource(i, r)
        return hands

    def deck(self, game):
        deck = np.zeros(5, int)
        for c in range(5):
            deck[DEV[c]] = game.dev_deck(c)
        return deck

    def to_ours(self, a):
        """Our action index for a fastCatan action other than the robber's."""
        for start, name, order in [
            (MONOPOLY, "play_monopoly", RESOURCE),
            (DISCARD, "discard", RESOURCE),
            (ROAD, "build_road", self.edge),
            (CITY, "build_city", self.node),
            (SETTLE, "build_settlement", self.node),
        ]:
            if start <= a < start + (5 if order is RESOURCE else len(order)):
                return self.env.action_id(name, order[a - start])
        if TRADE <= a < BUY:
            table, name, first = C.BANK_TRADES, "bank_trade", TRADE
        elif PLENTY <= a < MONOPOLY:
            table, name, first = C.YOP_PAIRS, "play_year_of_plenty", PLENTY
        else:
            simple = {
                ROLL: "roll",
                END: "end_turn",
                BUY: "buy_dev",
                KNIGHT: "play_knight",
                ROADS: "play_road_building",
            }
            return self.env.action_id(simple[a])
        pair = [RESOURCE[r] for r in divmod(a - first, 5)]
        if table is C.YOP_PAIRS:
            pair.sort()
        return self.env.action_id(name, int(np.flatnonzero((table == pair).all(1))[0]))

    def robber_actions(self, a):
        """{our action: their actions} for one place to move the robber to."""
        before, me = self.hands(self.game), self.game.actor_to_act
        tile = self.tile[a - ROBBER]
        outcomes = self.game.enumerate_outcomes(a)
        self.other.load_snapshot(outcomes[0][1])
        if self.other.flag == FLAG_STEAL:
            steals = [b for b in self.other.legal_actions() if b < PLAYER_TRADE]
            assert steals and all(STEAL <= b < STEAL + 4 for b in steals)
            found = {(b - STEAL - me) % 4: (a, b) for b in steals}
        else:  # nobody to rob, or a single victim who is robbed at once
            lost = np.flatnonzero((self.hands(self.other) < before).any(1))
            found = {int(lost[0] - me) % 4 if len(lost) else 0: (a,)}
        return {
            self.env.action_id("move_robber", tile * 4 + who): theirs
            for who, theirs in found.items()
        }

    def legal(self):
        """Check that both allow the same actions; return {ours: theirs}."""
        theirs = {}
        for a in self.game.legal_actions():
            if ROBBER <= a < STEAL:
                theirs |= self.robber_actions(a)
            elif a < PLAYER_TRADE:
                theirs[self.to_ours(a)] = (a,)
        ours = set(np.flatnonzero(self.fns["legal"](self.state)).tolist())
        differ = ours ^ set(theirs)
        if self.state.bank.sum() < 2:
            # Only we offer a single card here; see the top of this file.
            plenty = self.env.action_slices["play_year_of_plenty"]
            differ -= (ours - set(theirs)) & set(range(plenty.start, plenty.stop))
        assert not differ, [self.env.action_name(a) for a in differ]
        return theirs

    def step(self, rng, action, theirs):
        """Play in fastCatan, read off what was drawn, and play it here."""
        before, deck = self.hands(self.game), self.deck(self.game)
        for a in theirs:
            outcomes = self.game.enumerate_outcomes(a)
            chances = [p for p, _ in outcomes]
            assert abs(sum(chances) - 1) < 1e-6
            self.game.load_snapshot(rng.choices(outcomes, chances)[0][1])
        dice, stolen, card = 2, 0, 0
        if theirs[0] == ROLL:
            dice = self.game.dice_roll
        elif theirs[0] == BUY:
            card = int(np.flatnonzero(self.deck(self.game) < deck)[0])
        elif ROBBER <= theirs[0] < STEAL:
            lost = np.argwhere(self.hands(self.game) < before)
            stolen = int(lost[0][1]) if len(lost) else 0
        dice = np.array([max(1, dice - 6), min(6, dice - 1)], np.int32)
        chance = Chance(dice, np.int32(stolen), np.int32(card))
        self.state, _, illegal = self.fns["play"](
            jax.random.key(0), self.state, action, chance
        )
        assert not illegal
        self.state = jax.tree.map(np.asarray, self.state)

    def compare(self):
        """Compare the whole state."""
        s, g = self.state, self.game
        seat = lambda i: -1 if i == fastcatan.NO_PLAYER else i  # noqa: E731
        np.testing.assert_array_equal(s.hands, self.hands(g))
        np.testing.assert_array_equal(s.dev_deck, self.deck(g))
        assert [s.bank[RESOURCE[r]] for r in range(5)] == [g.bank(r) for r in range(5)]
        for i in range(4):
            for c in range(5):
                held = g.player_dev(i, c) + g.player_dev_bought(i, c)
                assert s.dev_hand[i, DEV[c]] == held
                if DEV[c] != C.VICTORY_POINT:  # never playable, so not tracked there
                    assert s.dev_new[i, DEV[c]] == g.player_dev_bought(i, c)
            assert s.dev_played[i, C.KNIGHT] == g.player_knights_played(i)
            assert s.road_length[i] == g.player_road_length(i)
            level = s.node_level[s.node_owner == i]
            assert C.MAX_ROADS - (s.edge_owner == i).sum() == g.player_road_count(i)
            left = C.MAX_SETTLEMENTS - (level == 1).sum()
            assert left == g.player_settlement_count(i)
            assert C.MAX_CITIES - (level == 2).sum() == g.player_city_count(i)
            assert s.to_discard[i] == g.player_discard_remaining(i)
        for n, ours in enumerate(self.node):
            level, owner = g.node(n) & 3, g.node(n) >> 2
            assert s.node_level[ours] == level
            assert s.node_owner[ours] == (owner if level else -1)
        for e, ours in enumerate(self.edge):
            assert s.edge_owner[ours] == seat(g.edge(e))
        assert s.robber == self.tile[g.robber_hex]
        assert s.longest_road == seat(g.longest_road_owner)
        assert s.largest_army == seat(g.largest_army_owner)
        public, total = self.fns["points"](s)
        assert public.tolist() == [g.player_vp_public(i) for i in range(4)]
        assert total.tolist() == [g.player_vp(i) for i in range(4)]
        assert bool(s.done) == g.done
        if g.done:
            assert s.winner == g.winner
            return
        assert s.acting_player == g.actor_to_act
        assert s.turn_player == g.current_player
        flags = {
            C.DISCARD: FLAG_DISCARD,
            C.ROBBER: FLAG_ROBBER,
            C.FREE_ROADS: FLAG_ROADS,
        }
        assert flags.get(int(s.phase), NO_FLAG) == g.flag


def play_game(env, fns, seed, stats):
    rng = random.Random(seed)
    style = ("random", "build", "roads")[seed % 3]
    pair = Pair(env, fns, seed)
    pair.compare()
    for _ in range(20_000):
        legal = pair.legal()
        action = choose(rng, env, legal, style)
        kind = C.KINDS[env._action_kind[action]]
        stats[kind] = stats.get(kind, 0) + 1
        pair.step(rng, action, legal[action])
        pair.compare()
        if pair.state.done:
            return "finished"
        if pair.game.turn_count >= 1990:  # fastCatan stops after 2000 turns
            break
    return "cut off"


def test_same_games():
    """CATAN_GAMES sets the number of games, CATAN_SEED the first one."""
    env = Catan(num_agents=4, max_steps=100_000)
    fns = {
        "legal": jax.jit(env.legal_actions),
        "play": jax.jit(env.play_with_chance),
        "points": jax.jit(lambda s: (env.public_vp(s), env.total_vp(s))),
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
    print(f"\n{ends}, {sum(stats.values())} actions: {stats}")
    assert ends.get("finished", 0) > games / 2
