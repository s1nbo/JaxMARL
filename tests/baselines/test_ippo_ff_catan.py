"""A tiny run of the Catan script: it trains, saves and continues."""

import json
import sys
from pathlib import Path

import jax
import numpy as np
import pytest

for package in ("distrax", "hydra", "optax", "wandb"):
    pytest.importorskip(package)
import wandb  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

FOLDER = Path(__file__).parents[2] / "baselines" / "IPPO"
sys.path.append(str(FOLDER))
import ippo_ff_catan as script  # noqa: E402


@pytest.mark.parametrize("num_agents", [2, 4])
def test_train_and_continue(tmp_path, num_agents, monkeypatch):
    monkeypatch.setattr(wandb, "log", lambda row: None)
    config = OmegaConf.load(FOLDER / "config" / "ippo_ff_catan.yaml")
    config = OmegaConf.to_container(config)
    config |= dict(
        NUM_ENVS=4,
        NUM_STEPS=8,
        TOTAL_TIMESTEPS=4 * 8 * 3,
        HIDDEN_SIZE=16,
        EVAL_EVERY=2,
        EVAL_GAMES=4,
        SAVE_DIR=str(tmp_path),
        ENV_KWARGS={"num_agents": num_agents, "victory_points": 3},
    )
    params = script.train(config)
    log = [json.loads(line) for line in open(tmp_path / "log.jsonl")]
    assert [row["env_step"] for row in log] == [0, 64, 96]
    assert all(0 <= row["win_rate_vs_rules"] <= 1 for row in log)

    # The run is complete: starting it again changes nothing.
    again = script.train(config)
    jax.tree.map(np.testing.assert_array_equal, params, again)
    with pytest.raises(ValueError, match="other settings"):
        script.train(config | {"LR": 1.0})
