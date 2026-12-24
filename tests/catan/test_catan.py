"""Rules, hidden information, seats and restarts."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxmarl.environments.catan import (
    Catan,
    Chance,
    load_state,
    random_player,
    rule_player,
    save_state,
)
from jaxmarl.environments.catan import board as B
from jaxmarl.environments.catan import catan as C

SEATS = [2, 3, 4]


@pytest.fixture(scope="module")
def games():
    """Per player count: env and states[game, time] of rule-based games."""
    out = {}
    for P in SEATS:
        env = Catan(num_agents=P, belief_particles=64, max_steps=400)

        def play(key, env=env):
            def step(state, key):
                k_act, k_mix, k_random, k_step = jax.random.split(key, 4)
                # Some random moves, to reach unusual positions too.
                action = jnp.where(
                    jax.random.bernoulli(k_mix, 0.2),
                    random_player(env, k_random, state),
                    rule_player(env, k_act, state),
                )
                new, reward, illegal = env.play(k_step, state, action)
                return new, (state, action, reward, illegal)

            k_reset, k_play = jax.random.split(key)
            state = env.reset(k_reset)[1]
            return jax.lax.scan(step, state, jax.random.split(k_play, 420))[1]

        keys = jax.random.split(jax.random.key(P), 16)
        out[P] = (env, *jax.jit(jax.vmap(play))(keys))
    return out


def pick(states, game, time):
    return jax.tree.map(lambda x: x[game, time], states)


def flat(states, every=7):
    """Some of the positions, as one batch."""
    return jax.tree.map(lambda x: jnp.concatenate(x[:, ::every]), states)


def set_nodes(state, seat, nodes, level=1):
    nodes = jnp.array(nodes)
    return state.replace(
        node_owner=state.node_owner.at[nodes].set(seat),
        node_level=state.node_level.at[nodes].set(level),
    )


def main_state(env, turn_player=0, **changes):
    """An empty board after setup, with `turn_player` to act."""
    state = env.reset(jax.random.key(0))[1]
    seat = jnp.int32(turn_player)
    return state.replace(
        phase=jnp.int32(C.MAIN),
        setup_index=jnp.int32(2 * env.num_agents),
        turn_player=seat,
        acting_player=seat,
        **changes,
    )


def act(env, state, kind, arg=0, dice=(1, 1), stolen=0, dev_card=0):
    chance = Chance(jnp.array(dice), jnp.int32(stolen), jnp.int32(dev_card))
    action = env.action_id(kind, arg)
    new, reward, illegal = env.play_with_chance(
        jax.random.key(0), state, action, chance
    )
    assert not illegal, f"{kind} {arg} is illegal"
    return new


# ------------------------------------------------------------------ whole games


@pytest.mark.parametrize("P", SEATS)
def test_games_stay_consistent(games, P):
    env, states, _, rewards, illegal = games[P]
    assert not illegal.any()
    np.testing.assert_array_equal(states.hands.sum(2) + states.bank, 19)
    dev = states.dev_hand.sum(2) + states.dev_played.sum(2) + states.dev_deck
    np.testing.assert_array_equal(dev, np.broadcast_to(C.DEV_DECK, dev.shape))
    for x in (states.hands, states.bank, states.dev_hand, states.dev_deck):
        assert (x >= 0).all()
    assert (states.dev_new <= states.dev_hand).all()
    # Exactly one player is paid, once, in each game that was won.
    won = np.asarray(states.winner[:, -1] >= 0)
    np.testing.assert_array_equal(rewards.sum((1, 2)), won)
    assert won.any()


@pytest.mark.parametrize("P", SEATS)
def test_seats_are_interchangeable(games, P):
    """Moving everybody one seat on changes no observation and no outcome."""
    env, states, actions, *_ = games[P]
    env = Catan(num_agents=P, max_steps=400)  # the samples use seat-wise keys
    per_seat = "hands dev_hand dev_new dev_played road_length to_discard last_gain"
    seats = (
        "node_owner edge_owner longest_road largest_army first_player turn_player "
        "acting_player last_actor last_victim winner"
    )

    def rotate(s):
        new = {k: jnp.roll(getattr(s, k), 1, axis=0) for k in per_seat.split()}
        for k in seats.split():
            v = getattr(s, k)
            new[k] = jnp.where(v >= 0, (v + 1) % P, -1)
        return s.replace(**new)

    def check(state, action, key):
        turned = rotate(state)
        a, ra, _ = env.play(key, state, action)
        b, rb, _ = env.play(key, turned, action)
        same = jnp.array_equal(env.legal_actions(state), env.legal_actions(turned))
        same &= jnp.array_equal(jnp.roll(ra, 1), rb)
        want = rotate(a)
        for x, y in zip(jax.tree.leaves(want), jax.tree.leaves(b)):
            same &= jnp.array_equal(x, y)
        for p in range(P):
            q = (p + 1) % P
            same &= jnp.array_equal(env.observe(a, p), env.observe(b, q))
        return same

    empty = states.belief[:, :, :, :0]
    batch = flat(states.replace(belief=empty))
    keys = jax.random.split(jax.random.key(0), len(batch.step))
    assert jax.jit(jax.vmap(check))(batch, actions[:, ::7].reshape(-1), keys).all()


# ----------------------------------------------------------- hidden information


@pytest.mark.parametrize("P", SEATS)
def test_observation_hides_cards(games, P):
    """Changing what a player cannot see leaves the observation unchanged."""
    env, states, *_ = games[P]

    def check(s, player):
        other = (player + 1) % P
        # Give the opponent other cards of the same number, from the bank.
        turned = jnp.roll(s.hands[other], 1)
        bank = s.bank + s.hands[other] - turned
        usable = ((bank > 0) == (s.bank > 0)).all() & (bank >= 0).all()
        swapped = s.replace(
            hands=s.hands.at[other].set(turned),
            bank=bank,
            dev_hand=s.dev_hand.at[other].set(jnp.roll(s.dev_hand[other], 1)),
            dev_new=s.dev_new.at[other].set(jnp.roll(s.dev_new[other], 1)),
            dev_deck=jnp.roll(s.dev_deck, 1),
        )
        same = jnp.array_equal(env.observe(s, player), env.observe(swapped, player))
        differs = ~jnp.array_equal(
            env.observe_full(s, player), env.observe_full(swapped, player)
        )
        return usable, same, differs

    for player in range(P):
        usable, same, differs = jax.jit(jax.vmap(check, (0, None)))(
            flat(states), player
        )
        assert usable.sum() > 100
        assert same[usable].all()
        assert differs[usable].all()


def test_bank_counts_setting(games):
    _, states, *_ = games[2]
    state = pick(states, 0, 100)
    hidden, shown = Catan(), Catan(show_bank_counts=True)
    part = hidden.obs_slices["bank_counts"]
    assert (hidden.observe(state, 0)[part] == 0).all()
    np.testing.assert_allclose(shown.observe(state, 0)[part], state.bank / 19)


@pytest.mark.parametrize("P", SEATS)
def test_resample_keeps_what_the_player_saw(games, P):
    env, states, *_ = games[P]
    batch = flat(states)
    keys = jax.random.split(jax.random.key(1), len(batch.step))
    for player in range(P):
        new, ok = jax.vmap(env.resample_hidden, (0, 0, None))(keys, batch, player)
        observe = jax.vmap(env.observe, (0, None))
        np.testing.assert_array_equal(observe(batch, player), observe(new, player))
        np.testing.assert_array_equal(new.hands[:, player], batch.hands[:, player])
        np.testing.assert_array_equal(
            new.dev_hand[:, player], batch.dev_hand[:, player]
        )
        np.testing.assert_array_equal(new.hands.sum(1), batch.hands.sum(1))
        np.testing.assert_array_equal(new.hands.sum(2), batch.hands.sum(2))
        np.testing.assert_array_equal(new.dev_hand.sum(2), batch.dev_hand.sum(2))
        assert (new.hands >= 0).all() and (new.dev_deck >= 0).all()
        assert (new.dev_new <= new.dev_hand).all()
        assert (new.dev_hand != batch.dev_hand).any()
        vp = jax.vmap(env.total_vp)(new)
        playing = ok & ~batch.done
        others = np.arange(P) != player
        early = (vp >= 10) & (jax.vmap(env.public_vp)(new) < 10)
        assert not early[playing][:, others].any()
        if P == 2:  # the opponent's resources follow from what was seen
            assert ok.all()
            np.testing.assert_array_equal(new.hands, batch.hands)
        else:
            assert ok.mean() > 0.8
            assert (new.hands != batch.hands).any()


def test_resampled_dev_cards_have_the_right_odds():
    """The opponent holds 3 cards, one of them bought this turn."""
    env = Catan(victory_points=10)
    hand = jnp.array([[2, 0, 0, 0, 1], [3, 0, 0, 0, 0]])
    new = jnp.array([[0, 0, 0, 0, 0], [1, 0, 0, 0, 0]])
    state = main_state(
        env, dev_hand=hand, dev_new=new, dev_deck=jnp.array([9, 2, 2, 2, 4])
    )
    keys = jax.random.split(jax.random.key(0), 40_000)
    out, ok = jax.vmap(env.resample_hidden, (0, None, None))(keys, state, 0)
    assert ok.all()
    pile = np.array([12, 2, 2, 2, 4])  # everything player 0 does not see
    np.testing.assert_allclose(out.dev_hand[:, 1].mean(0), 3 * pile / 22, atol=0.02)
    np.testing.assert_allclose(out.dev_new[:, 1].mean(0), pile / 22, atol=0.01)

    # At 9 public points the opponent cannot hold a victory point card.
    state = set_nodes(state, 1, [0, 10, 20, 30], level=2)
    state = set_nodes(state, 1, [40])
    out, ok = jax.vmap(env.resample_hidden, (0, None, None))(keys, state, 0)
    assert ok.all() and (out.dev_hand[:, 1, 4] == 0).all()
    rest = pile * [1, 1, 1, 1, 0]
    np.testing.assert_allclose(out.dev_hand[:, 1].mean(0), 3 * rest / 18, atol=0.02)


def test_unseen_steal_is_tracked():
    """Player 0 robs player 1; player 2 can only guess the card."""
    env = Catan(num_agents=3, belief_particles=4000)
    hands = jnp.array([[0, 0, 0, 0, 0], [3, 0, 0, 0, 1], [0, 2, 0, 0, 0]])
    state = main_state(env, hands=hands, bank=19 - hands.sum(0))
    state = state.replace(
        belief=jnp.broadcast_to(hands, state.belief.shape),
        phase=jnp.int32(C.ROBBER),
        return_phase=jnp.int32(C.MAIN),
        robber=jnp.int32(18),
    )
    state = set_nodes(state, 1, [int(B.TILE_NODES[0][0])])
    state = act(env, state, "move_robber", 0 * 3 + 1, stolen=C.B.ORE)
    ore = state.belief[:, :, 0, 4]
    assert (ore[0] == 1).all() and (ore[1] == 1).all()  # thief and victim know
    assert abs(ore[2].mean() - 0.25) < 0.03
    # The observation gives the card to thief and victim only.
    part = env.obs_slices["last_stolen"]
    shown = [env.observe(state, p)[part].sum() for p in range(3)]
    assert shown == [1, 1, 0]
    # The victim then pays with wood; three left would need four before.
    later = state.replace(
        acting_player=jnp.int32(1),
        phase=jnp.int32(C.DISCARD),
        to_discard=jnp.array([0, 3, 0]),
    )
    for _ in range(3):
        later = act(env, later, "discard", C.B.WOOD)
    assert (later.belief[2, :, 0, 4] == 1).all()
    assert not later.belief_failed.any()


# ----------------------------------------------------------- restart and finish


def test_restart_with_new_dice(games):
    env, states, actions, *_ = games[2]
    turn = int(np.argmax(np.asarray(states.phase[0]) == C.ROLL))
    state = pick(states, 0, turn)
    roll = env.action_id("roll")
    again = [env.play(jax.random.key(5), state, roll)[0] for _ in range(2)]
    jax.tree.map(np.testing.assert_array_equal, *again)
    keys = jax.random.split(jax.random.key(0), 36_000)
    dice = jax.vmap(lambda k: env.play(k, state, roll)[0].last_dice)(keys).sum(1)
    share = np.bincount(dice, minlength=13) / len(keys)
    np.testing.assert_allclose(share, B.PIPS / 36, atol=0.01)


def test_save_and_load(games, tmp_path):
    env, states, *_ = games[3]
    save_state(tmp_path / "batch.npz", env, states)
    env2, states2 = load_state(tmp_path / "batch.npz")
    assert env2.config() == env.config()
    jax.tree.map(np.testing.assert_array_equal, states, states2)


def test_finished_and_illegal():
    env = Catan(max_steps=5)
    actions = lambda a: {agent: a for agent in env.agents}  # noqa: E731
    key = jax.random.key(0)
    _, state = env.reset(key)
    _, same, reward, dones, info = env.step_env(
        key, state, actions(env.action_id("end_turn"))
    )
    assert info["illegal"].all() and not dones["__all__"] and same.step == 1
    np.testing.assert_array_equal(same.node_owner, state.node_owner)
    for _ in range(4):
        action = jnp.argmax(env.legal_actions(same))
        obs, same, reward, dones, info = env.step_env(key, same, actions(action))
    assert dones["__all__"] and info["truncated"].all() and not info["won"].any()
    assert env.legal_actions(same).sum() == 1 and env.legal_actions(same)[env.noop]
    _, after, reward, dones, _ = env.step_env(key, same, actions(0))
    jax.tree.map(np.testing.assert_array_equal, same, after)
    assert dones["__all__"] and reward["agent_0"] == 0
    # `step` starts a new game instead.
    _, before_end = env.reset(key)
    before_end = before_end.replace(step=jnp.int32(4))
    _, fresh, _, dones, _ = env.step(key, before_end, actions(env.action_id("roll")))
    assert dones["__all__"] and fresh.step == 0


# ------------------------------------------------------------------- rare rules


@pytest.mark.parametrize(
    "rule, both, alone", [("official", (0, 0), (2, 0)), ("none", (0, 0), (0, 0))]
)
def test_bank_shortage(rule, both, alone):
    env = Catan(bank_shortage=rule)
    state = main_state(env)
    tile = int(np.argmax(np.asarray(state.tile_resource) == B.WOOD))
    number = int(state.tile_number[tile])
    dice = (number // 2, number - number // 2)
    state = state.replace(
        phase=jnp.int32(C.ROLL),
        bank=state.bank.at[B.WOOD].set(2),
        tile_number=jnp.where(jnp.arange(19) == tile, number, 0),
    )
    corners = B.TILE_NODES[tile]
    one = set_nodes(state, 0, [corners[0], corners[2]], level=2)
    out = act(env, one, "roll", dice=dice)
    assert tuple(out.hands[:, B.WOOD].tolist()) == alone
    two = set_nodes(set_nodes(state, 0, [corners[0]], 2), 1, [corners[2]], 2)
    out = act(env, two, "roll", dice=dice)
    assert tuple(out.hands[:, B.WOOD].tolist()) == both


def test_seven_discards_half_then_robber():
    env = Catan()
    hands = jnp.array([[7, 0, 0, 0, 0], [5, 4, 0, 0, 0]])
    state = main_state(env, hands=hands, bank=19 - hands.sum(0))
    state = act(env, state.replace(phase=jnp.int32(C.ROLL)), "roll", dice=(3, 4))
    assert state.phase == C.DISCARD and state.acting_player == 1
    assert state.to_discard.tolist() == [0, 4]
    for _ in range(4):
        state = act(env, state, "discard", B.BRICK)
    assert state.phase == C.ROBBER and state.acting_player == 0
    assert state.hands[1].tolist() == [5, 0, 0, 0, 0]


def test_new_dev_card_has_to_wait():
    env = Catan()
    hands = jnp.array([[0, 0, 1, 1, 1], [0, 0, 0, 0, 0]])
    state = act(env, main_state(env, hands=hands), "buy_dev", dev_card=C.KNIGHT)
    knight = env.action_id("play_knight")
    assert not env.legal_actions(state)[knight]
    state = act(env, state, "end_turn")
    state = act(env, state, "roll")
    state = act(env, state, "end_turn")
    assert env.legal_actions(state)[knight]  # also before rolling
    state = act(env, state, "play_knight")
    assert state.phase == C.ROBBER and state.return_phase == C.ROLL


def path_of_roads(start_edge, length, avoid=()):
    """A simple path of edges, found by depth-first search."""

    def extend(path, node, seen):
        if len(path) == length:
            return path
        for e, n in zip(B.NODE_EDGES[node], B.NODE_NEIGHBORS[node]):
            if e < 72 and n not in seen and n not in avoid:
                found = extend(path + [int(e)], n, seen | {n})
                if found:
                    return found

    a, b = B.EDGE_NODES[start_edge]
    return extend([start_edge], b, {a, b})


def test_cut_road_moves_or_drops_the_bonus():
    """Player 0 settles in the middle of player 1's road of 6 (cut 3 + 3)."""
    env = Catan(num_agents=3)
    path = path_of_roads(0, 6)
    middle = (set(B.EDGE_NODES[path[2]]) & set(B.EDGE_NODES[path[3]])).pop()
    third = next(int(e) for e in B.NODE_EDGES[middle] if e < 72 and e not in path)
    nodes = {int(n) for e in path for n in B.EDGE_NODES[e]}
    other = next(p for e in range(71, 0, -1) if (p := path_of_roads(e, 5, nodes)))
    edges = jnp.full(72, -1).at[jnp.array(path)].set(1).at[third].set(0)
    hands = jnp.zeros((3, 5), jnp.int32).at[0].set(jnp.array([1, 1, 1, 1, 0]))
    state = main_state(
        env,
        hands=hands,
        edge_owner=edges,
        road_length=jnp.array([1, 6, 0]),
        longest_road=jnp.int32(1),
    )
    out = act(env, state, "build_settlement", int(middle))
    assert out.road_length.tolist() == [1, 3, 0] and out.longest_road == -1

    # If player 2 has 5 roads, the bonus goes there, even off turn. Player 2
    # reaches 10 points with it but only wins when their own turn starts.
    owned = state.replace(
        edge_owner=edges.at[jnp.array(other)].set(2),
        road_length=jnp.array([1, 6, 5]),
        dev_hand=jnp.zeros((3, 5), jnp.int32).at[2, C.VICTORY_POINT].set(8),
    )
    out = act(env, owned, "build_settlement", int(middle))
    assert out.longest_road == 2 and env.total_vp(out)[2] == 10
    assert out.winner == -1 and not out.done
    out = act(env, out, "end_turn")
    assert out.winner == -1
    out = act(env, out, "roll")
    out = act(env, out, "end_turn")
    assert out.winner == 2 and out.done


def test_tie_does_not_take_the_bonus():
    env = Catan()
    first = path_of_roads(0, 5)
    nodes = {int(n) for e in first for n in B.EDGE_NODES[e]}
    second = next(p for e in range(71, 0, -1) if (p := path_of_roads(e, 6, nodes)))
    edges = jnp.full(72, -1).at[jnp.array(first)].set(1)
    edges = edges.at[jnp.array(second[:4])].set(0)
    hands = jnp.array([[2, 2, 0, 0, 0], [0, 0, 0, 0, 0]])
    state = main_state(
        env,
        hands=hands,
        edge_owner=edges,
        road_length=jnp.array([4, 5]),
        longest_road=jnp.int32(1),
    )
    state = act(env, state, "build_road", second[4])
    assert state.road_length.tolist() == [5, 5] and state.longest_road == 1
    state = act(env, state, "build_road", second[5])
    assert state.road_length.tolist() == [6, 5] and state.longest_road == 0


@pytest.mark.parametrize("target", [3, 6])
def test_victory_point_target(target):
    env = Catan(victory_points=target, max_steps=1500)

    def play(key):
        def body(carry):
            state, key = carry
            key, a, b = jax.random.split(key, 3)
            return env.play(b, state, rule_player(env, a, state))[0], key

        start = (env.reset(key)[1], key)
        return jax.lax.while_loop(lambda c: ~c[0].done, body, start)[0]

    end = jax.jit(jax.vmap(play))(jax.random.split(jax.random.key(0), 16))
    assert (end.winner >= 0).all()
    top = jax.vmap(env.total_vp)(end).max(1)
    assert (top >= target).all() and (top <= target + 2).all()


# --------------------------------------------------------------------- settings


def test_trade_phase_is_reserved():
    off = Catan()
    with pytest.warns(UserWarning, match="not implemented"):
        on = Catan(player_trading=True)
    for kind in C.KINDS[:-2]:
        assert on.action_slices[kind] == off.action_slices[kind]
    state = main_state(on).replace(phase=jnp.int32(C.ROLL))
    state = act(on, state, "roll", dice=(1, 1))
    assert state.phase == C.TRADE
    assert act(on, state, "finish_trading").phase == C.MAIN
    assert act(off, main_state(off).replace(phase=jnp.int32(C.ROLL)), "roll").phase == (
        C.MAIN
    )


@pytest.mark.parametrize("placement", ["spiral", "random"])
def test_layouts(placement):
    layout = partial(B.random_layout, number_placement=placement)
    res, num, port = jax.vmap(layout)(jax.random.split(jax.random.key(0), 50))
    np.testing.assert_array_equal(jnp.sort(res, 1), [np.sort(B.TILE_BAG)] * 50)
    np.testing.assert_array_equal(jnp.sort(port, 1), [np.sort(B.PORT_BAG)] * 50)
    np.testing.assert_array_equal(num == 0, res == B.DESERT)
    np.testing.assert_array_equal(
        jnp.sort(num, 1), [np.sort(np.append(B.TOKENS, 0))] * 50
    )


def test_bad_settings():
    for bad in (
        {"num_agents": 5},
        {"victory_points": 2},
        {"number_placement": "x"},
        {"bank_shortage": "x"},
    ):
        with pytest.raises(ValueError):
            Catan(**bad)
