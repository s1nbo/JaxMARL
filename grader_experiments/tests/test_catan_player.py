import json
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from flax import serialization
from flax.training.train_state import TrainState
from gradelab.catan_player import load_player
from gradelab.games.catan import CatanGameAdapter

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "baselines/IPPO"))


def test_loaded_player_moves_like_the_script(tmp_path):
    script = pytest.importorskip("ippo_ff_catan")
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
