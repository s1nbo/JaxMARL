import json
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from flax import serialization
from flax.training.train_state import TrainState
from gradelab import train_catan_players
from gradelab.catan_player import load_player
from gradelab.games.catan import CatanGameAdapter
from gradelab.train_catan_players import load_script, settings


def test_loaded_player_moves_like_the_script(tmp_path):
    script = load_script()
    game = CatanGameAdapter(victory_points=10)
    net = script.ActorCritic(game.num_actions, 32)
    legal = jnp.ones(game.num_actions, bool)
    params = net.init(jax.random.PRNGKey(0), jnp.zeros(game.obs_dim), legal)
    ts = TrainState.create(apply_fn=net.apply, params=params, tx=optax.adam(1e-3))
    key = jax.random.PRNGKey(1)
    saved = serialization.to_bytes((3, ts, key))
    (tmp_path / "checkpoint.msgpack").write_bytes(saved)
    rules = {"num_agents": 2, "victory_points": 10, "vp_reward": 0.05}
    (tmp_path / "config.json").write_text(json.dumps({"ENV_KWARGS": rules}))

    obs = game.observe(game.reset(key), 0)
    want = net.apply(params, obs, legal)[0].logits
    got = jax.nn.log_softmax(load_player(game, tmp_path)(obs))
    np.testing.assert_allclose(got, jax.nn.log_softmax(want), atol=1e-4)

    with pytest.raises(ValueError, match="victory_points"):
        load_player(CatanGameAdapter(victory_points=5), tmp_path)
    with pytest.raises(ValueError, match="show_bank_counts"):
        load_player(CatanGameAdapter(show_bank_counts=True), tmp_path)

    # The same player in a shorter game: it reads the goal it knows and moves alike
    short = CatanGameAdapter(victory_points=5, shown_victory_points=10)
    gs = short.reset(key)
    np.testing.assert_array_equal(short.observe(gs, 0), obs)
    np.testing.assert_array_equal(short.observe_full(gs, 1), game.observe_full(gs, 1))
    np.testing.assert_array_equal(
        load_player(short, tmp_path)(short.observe(gs, 0)), load_player(game, tmp_path)(obs)
    )  # fmt: skip
    real = CatanGameAdapter(victory_points=5).observe(gs, 0)
    assert (real != obs).sum() == 1


def test_training_settings_follow_the_grader_config():
    cfg = dict(
        game_settings=dict(show_bank_counts=True),
        player=dict(NUM_ENVS=8),
        player_from="x/{seed}",
    )
    out = settings(cfg, 3)
    assert out["SAVE_DIR"] == "x/3" and out["SEED"] == 3 and out["NUM_ENVS"] == 8
    assert out["LR"] == 5e-4 and out["TOTAL_TIMESTEPS"] == 1e9
    assert (
        out["ENV_KWARGS"]["show_bank_counts"] and out["ENV_KWARGS"]["num_agents"] == 2
    )


def test_one_player_can_be_trained_alone(tmp_path, monkeypatch):
    trained = []
    script = SimpleNamespace(train=lambda config: trained.append(config["SEED"]))
    monkeypatch.setattr(train_catan_players, "load_script", lambda: script)
    path = tmp_path / "c.yaml"
    path.write_text(json.dumps({"player_from": "x/{seed}", "player_seeds": [0, 1]}))
    train_catan_players.main(path, ["player=1"])
    assert trained == [1]
    train_catan_players.main(path)
    assert trained == [1, 0, 1]
    for wrong in (["player=2"], ["report"]):
        with pytest.raises(ValueError, match="Unknown player"):
            train_catan_players.main(path, wrong)
