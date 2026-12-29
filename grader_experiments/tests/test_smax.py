import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import yaml
from gradelab import run, run_exploit
from gradelab.check_game import check_game
from gradelab.games.smax import MOVES, STOP, SmaxGameAdapter

GAME = SmaxGameAdapter(units=3, max_steps=30)
STEP = jax.jit(GAME.step)


def fight(gs, **changes):
    return gs.replace(env=gs.env.replace(**changes))


def close_together(gs):
    """Both armies in shooting range of each other, away from the walls."""
    place = jnp.array([[14, 14], [14, 16], [14, 18], [17, 14], [17, 16], [17, 18.0]])
    return fight(gs, unit_positions=place)


@pytest.mark.parametrize("units", [1, 3])
def test_game_checks(units):
    out = check_game(SmaxGameAdapter(units, max_steps=12), num_games=8)
    assert out["max_length"] <= 12 * 2 * units and out["hidden_cards_moved"]


def test_plays_exactly_like_jaxmarl():
    """Six steps here are one step there, also in a fight."""
    env, key = GAME.env, jax.random.PRNGKey(1)
    gs = close_together(GAME.reset(key))
    state, env_step = gs.env, jax.jit(env.step_env)
    rng = np.random.default_rng(0)
    for t in range(8):
        orders = {}
        k = jax.random.fold_in(key, t)
        for i in range(6):
            assert int(GAME.current_player(gs)) == i // 3
            legal = np.flatnonzero(GAME.legal_actions(gs))
            a = int(legal[-1] if t % 2 else rng.choice(legal))  # shoot, or anything
            # seat 1 lists its units backwards and sees the field turned around
            unit = i if i < 3 else 5 - (i - 3)
            orders[env.agents[unit]] = a if i < 3 else int(GAME.turned[a])
            assert env.get_avail_actions(state)[env.agents[unit]][a] == 1
            gs, _ = STEP(k, gs, a)
        state = env_step(k, state, {a: jnp.array(orders[a]) for a in env.agents})[1]
        jax.tree.map(np.testing.assert_array_equal, gs.env, state)
    assert (np.asarray(gs.env.unit_health) < 45).any()


def test_both_seats_see_the_same_game():
    """Turn the field by half a circle and swap the armies: the views swap."""
    gs = GAME.reset(jax.random.PRNGKey(2))
    gs = fight(gs, unit_health=jnp.arange(10.0, 70, 10).clip(0, 45))
    env = gs.env
    other = fight(
        gs,
        unit_positions=32 - env.unit_positions[::-1],
        unit_health=env.unit_health[::-1],
    )
    # seat 0 to act in one, seat 1 in the other
    a, b = gs, other.replace(count=jnp.array(3))
    np.testing.assert_allclose(GAME.observe(a, 0), GAME.observe(b, 1), atol=1e-6)
    np.testing.assert_allclose(GAME.score(a), GAME.score(b)[::-1], atol=1e-6)
    # and the same order to the first unit of the list does the same thing
    key = jax.random.PRNGKey(0)
    for move in range(MOVES):
        c, d = a, b
        for order in (move, STOP, STOP, STOP, STOP, STOP):
            c, _ = STEP(key, c, order)
        for order in (move, STOP, STOP):  # seat 0 has been told to stop already
            d, _ = STEP(key, d, order)
        assert int(c.count) == int(d.count) == 0
        seen = GAME.observe(c, 0)[: 6 * 10], GAME.observe(d, 1)[: 6 * 10]
        np.testing.assert_allclose(*seen, atol=1e-5)


def test_orders_of_the_other_army_are_hidden():
    gs = close_together(GAME.reset(jax.random.PRNGKey(0)))
    a, b = gs, gs
    for x, y in ((0, MOVES), (1, MOVES + 1), (2, STOP)):
        a, b = (
            STEP(jax.random.PRNGKey(0), a, x)[0],
            STEP(jax.random.PRNGKey(0), b, y)[0],
        )
    assert int(GAME.current_player(a)) == 1
    np.testing.assert_array_equal(GAME.observe(a, 1), GAME.observe(b, 1))
    assert (GAME.observe(a, 0) != GAME.observe(b, 0)).any()
    assert (GAME.observe_full(a, 1) != GAME.observe_full(b, 1)).any()
    keys = jax.random.split(jax.random.PRNGKey(1), 200)
    drawn = jax.vmap(lambda k: GAME.resample_hidden(k, a, 1)[0].orders)(keys)
    assert (drawn[:, 3:] == a.orders[3:]).all() and len(np.unique(drawn[:, 0])) > 4
    kept = jax.vmap(lambda k: GAME.resample_hidden(k, a, 0)[0].orders)(keys)
    assert (kept == a.orders).all()


def test_outcomes():
    gs = GAME.reset(jax.random.PRNGKey(0))
    for alive, want in (
        ([1, 0, 0, 0, 0, 0], [1, 0]),
        ([0, 0, 0, 0, 1, 1], [0, 1]),
        ([0, 0, 0, 0, 0, 0], [0.5, 0.5]),
        ([1, 0, 0, 0, 0, 1], [0.5, 0.5]),
    ):
        end = fight(gs, unit_alive=jnp.array(alive, bool))
        np.testing.assert_array_equal(GAME.outcome(end), want)


def test_win_is_paid_once_and_dead_units_only_stop():
    gs = close_together(GAME.reset(jax.random.PRNGKey(0)))
    health = jnp.array([45.0, 45, 45, 0, 5, 0])
    gs = fight(gs, unit_health=health, unit_alive=health > 0)
    paid = np.zeros(2)
    for i in range(6):
        legal = GAME.legal_actions(gs)
        assert legal[STOP]
        if i >= 3:  # its list runs backwards: dead, alive, dead
            assert int(legal.sum()) == 1 or i == 4
        # the middle enemy of the list is the one that lives
        gs, r = STEP(jax.random.PRNGKey(0), gs, MOVES + 1 if i < 3 else STOP)
        paid += np.asarray(r)
    assert bool(GAME.is_done(gs))
    np.testing.assert_array_equal(paid, [1, 0])
    assert float(GAME.shaping(gs)[0]) == pytest.approx(5 / 135)


def test_whole_chain_from_the_configs(tmp_path):
    folder = Path(__file__).parents[1] / "configs"
    base, train = (
        yaml.safe_load((folder / f"{n}.yaml").read_text())
        for n in ("smax_full", "exploit_smax")
    )
    base["game_settings"]["max_steps"] = 8
    base["player"] |= dict(hidden=8, num_envs=4, num_steps=8, total_timesteps=32)
    base["replays"] = dict(positions=16, replays=4, position_batch=8, turn_bins=2)
    base["graders"] |= dict(hidden=8, rounds=1, games_per_round=8, batch_games=4)
    train["exploit"] |= dict(cut=[5, 9], updates=1, games=8, eval_every=1)
    train["exploit"] |= dict(eval_games=8, eval_batch=8, critic_hidden=8)
    base |= dict(out=str(tmp_path / "in"), player_seeds=[0], grader_seeds=[0])
    train |= dict(out=str(tmp_path / "out"), graders_from=str(tmp_path / "in.yaml"))
    for name, cfg in (("in", base), ("out", train)):
        (tmp_path / f"{name}.yaml").write_text(yaml.safe_dump(cfg))
    run.main(tmp_path / "in.yaml")
    run_exploit.main(tmp_path / "out.yaml")
    result = json.loads((tmp_path / "out/report.json").read_text())
    assert [x["reward"] for x in result["summary"]] == train["exploit"]["rewards"]
