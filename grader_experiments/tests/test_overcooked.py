import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import yaml
from gradelab import run, run_exploit
from gradelab.check_game import check_game
from gradelab.games.catan import CatanGameAdapter
from gradelab.games.overcooked import OvercookedGameAdapter
from gradelab.player import (
    DEFAULTS,
    as_policy,
    make_update,
    shaping_weight,
    train_player,
)
from test_memory_player import Recall

from jaxmarl.environments.overcooked import overcooked_layouts

UP, DOWN, RIGHT, LEFT, STAY, INTERACT = range(6)
# Seat 0 alone in the cramped room, from its fixed start: three onions into the pot,
# a plate, 20 steps of cooking, the soup out of the pot and to the counter
SOUP = [
    *[LEFT, INTERACT, RIGHT, UP, INTERACT] * 3,
    *[DOWN, LEFT, DOWN, INTERACT, RIGHT, UP, UP],
    *[STAY] * 20,
    *[INTERACT, DOWN, RIGHT, DOWN, INTERACT],
]


@pytest.mark.parametrize("layout", list(overcooked_layouts))
def test_game_checks(layout):
    out = check_game(OvercookedGameAdapter(layout, max_steps=40), num_games=8)
    assert out["mean_length"] == 80 and out["hidden_cards_moved"]


def test_plays_exactly_like_jaxmarl():
    """Two steps here are one step there, with the same views and rewards."""
    game = OvercookedGameAdapter("cramped_room", max_steps=60)
    env, key = game.env, jax.random.PRNGKey(3)
    moves = np.array(jax.random.randint(key, (60, 2), 0, game.num_actions))
    moves[: len(SOUP), 0] = SOUP  # so that a soup is delivered
    moves[: len(SOUP), 1] = STAY
    obs, state = env.reset(key)
    gs, step, env_step = game.reset(key), jax.jit(game.step), jax.jit(env.step_env)
    soups = 0
    for a, b in moves:
        for p, name in enumerate(env.agents):
            view = game.observe(gs, p)[: game.view_dim]
            np.testing.assert_array_equal(view, obs[name].ravel())
        assert int(game.current_player(gs)) == 0
        gs, first = step(key, gs, a)
        assert int(game.current_player(gs)) == 1 and not first.any()
        gs, reward = step(key, gs, b)
        obs, state, want, dones, info = env_step(
            key, state, {"agent_0": a, "agent_1": b}
        )
        np.testing.assert_allclose(reward * 20, [want[n] for n in env.agents])
        shaped = [info["shaped_reward"][n] for n in env.agents]
        np.testing.assert_allclose(game.shaping(gs) * 20, shaped)
        assert bool(game.is_done(gs)) == bool(dones["__all__"])
        soups += float(want["agent_0"]) / 20
    assert soups == 1 and bool(game.is_done(gs))
    # three onions and a picked-up soup were rewarded too, but do not count
    np.testing.assert_array_equal(game.outcome(gs), [1, 1])


def test_a_chosen_move_is_hidden_from_the_other_cook():
    game = OvercookedGameAdapter("coord_ring", max_steps=40)
    key = jax.random.PRNGKey(0)
    start = game.reset(key)
    a, b = (game.step(key, start, m)[0] for m in (UP, INTERACT))
    np.testing.assert_array_equal(game.observe(a, 1), game.observe(b, 1))
    assert (game.observe(a, 0) != game.observe(b, 0)).any()
    assert (game.observe_full(a, 1) != game.observe_full(b, 1)).any()
    # only seat 1 has something to redraw, and only then
    keys = jax.random.split(key, 50)
    drawn = jax.vmap(lambda k: game.resample_hidden(k, a, 1)[0].chosen)(keys)
    assert set(drawn.tolist()) == set(range(game.num_actions))
    for gs, seat in ((a, 0), (start, 0), (start, 1)):
        kept = jax.vmap(lambda k: game.resample_hidden(k, gs, seat)[0].chosen)(keys)
        assert (kept == gs.chosen).all()


def test_outcome_cannot_exceed_the_scale():
    assert OvercookedGameAdapter("cramped_room", max_steps=400).outcome_scale == 20
    assert OvercookedGameAdapter("coord_ring", max_steps=200).outcome_scale == 20


class Bonus:
    """One move per game and no reward, but the extra reward pays for move 1."""

    num_players, num_actions, obs_dim = 1, 2, 1

    def reset(self, key):
        return dict(done=jnp.array(False), paid=jnp.array(0.0))

    def step(self, key, gs, action):
        return dict(done=jnp.array(True), paid=1.0 * action), jnp.zeros(1)

    def current_player(self, gs):
        return jnp.array(0)

    def legal_actions(self, gs):
        return jnp.ones(2, bool)

    def is_done(self, gs):
        return gs["done"]

    def observe(self, gs, player):
        return jnp.ones(1)

    def shaping(self, gs):
        return gs["paid"][None]


@pytest.mark.parametrize("shaping_steps, learns", [(0, False), (1e9, True)])
def test_extra_reward_trains_but_is_not_in_the_return(tmp_path, shaping_steps, learns):
    cfg = dict(hidden=8, num_envs=64, num_steps=8, lr=1e-2, ent_coef=0.0)
    cfg |= dict(total_timesteps=64 * 8 * 30, shaping_steps=shaping_steps)
    params = train_player(Bonus(), cfg, 0, tmp_path)
    logits = as_policy(Bonus(), cfg, params)(jnp.ones(1))
    assert (jax.nn.softmax(logits)[1] > 0.95) == learns
    assert json.loads((tmp_path / "player_log.jsonl").read_text())["mean_return"] == 0


def test_extra_reward_fades_to_zero():
    # 100 steps per update and 6 optimiser steps per update
    cfg = dict(num_envs=10, num_steps=10, update_epochs=2, num_minibatches=3)
    cfg["shaping_steps"] = 400
    got = [float(shaping_weight(cfg, 6 * updates)) for updates in (0, 1, 2, 4, 9)]
    np.testing.assert_allclose(got, [1, 0.75, 0.5, 0, 0])


def test_training_stops_at_the_wanted_strength(tmp_path):
    """The random player gets about 1/3 right in Recall, so 0.1 is reached at once."""
    cfg = dict(hidden=8, num_envs=16, num_steps=12, updates_per_save=2)
    cfg |= dict(total_timesteps=16 * 12 * 10, stop_at_return=0.1)
    log = tmp_path / "player_log.jsonl"
    first = train_player(Recall(), cfg, 0, tmp_path)
    assert [json.loads(x)["steps"] for x in log.open()] == [16 * 12 * 2]
    again = train_player(Recall(), cfg, 0, tmp_path)
    assert len(log.read_text().splitlines()) == 1
    jax.tree.map(np.testing.assert_array_equal, first, again)
    # a strength that is never reached changes nothing
    train_player(Recall(), {**cfg, "stop_at_return": 9.0}, 0, tmp_path / "all")
    lines = (tmp_path / "all/player_log.jsonl").read_text().splitlines()
    assert json.loads(lines[-1])["steps"] == cfg["total_timesteps"]


def test_only_games_with_an_extra_reward_can_use_it():
    with pytest.raises(ValueError, match="no extra reward"):
        make_update(
            CatanGameAdapter(victory_points=4), {**DEFAULTS, "shaping_steps": 5}
        )


def test_whole_chain_from_the_configs(tmp_path):
    """Both real configs in tiny sizes, in the order hpc/chain.sbatch runs them."""
    folder = Path(__file__).parents[1] / "configs"
    names = "overcooked_full", "exploit_overcooked"
    base, train = (yaml.safe_load((folder / f"{n}.yaml").read_text()) for n in names)
    base["game_settings"]["max_steps"] = 25
    base["player"] |= dict(hidden=8, num_envs=4, num_steps=8, total_timesteps=32)
    base["replays"] = dict(positions=16, replays=4, position_batch=8, turn_bins=2)
    base["graders"] |= dict(hidden=8, rounds=1, games_per_round=8, batch_games=4)
    train["exploit"] |= dict(cut=[5, 9], updates=1, games=8, eval_every=1)
    train["exploit"] |= dict(eval_games=8, eval_batch=8, critic_hidden=8)
    base |= dict(out=str(tmp_path / "in"), player_seeds=[0])
    train |= dict(out=str(tmp_path / "out"), graders_from=str(tmp_path / "in.yaml"))
    paths = tmp_path / "in.yaml", tmp_path / "out.yaml"
    for path, cfg in zip(paths, (base, train)):
        path.write_text(yaml.safe_dump(cfg))
    run.main(paths[0], ("player", "positions", "graders", "player=0"))
    run_exploit.main(paths[1], ("train", "player=0"))
    run.main(paths[0], ("report",))
    run_exploit.main(paths[1], ("report",))
    assert (tmp_path / "in/error_by_turn.png").exists()
    result = json.loads((tmp_path / "out/report.json").read_text())
    assert [x["reward"] for x in result["summary"]] == train["exploit"]["rewards"]


def test_new_grader_seeds_change_nothing_else():
    """They write into the same folders, so every other setting has to agree."""
    folder = Path(__file__).parents[1] / "configs"

    def load(name):
        return yaml.safe_load((folder / f"{name}.yaml").read_text())

    for name in ("overcooked", "exploit_overcooked"):
        old = load("overcooked_full" if name == "overcooked" else name)
        new = load(f"{name}_seeds")
        assert new.pop("grader_seeds") == [0, 1, 2]
        assert old.pop("grader_seeds", [0]) == [0]
        if name == "exploit_overcooked":
            assert new.pop("graders_from") == "configs/overcooked_seeds.yaml"
            assert old.pop("graders_from") == "configs/overcooked_full.yaml"
        assert new == old
