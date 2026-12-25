import subprocess
import sys

import numpy as np
import pytest
from safetensors.numpy import load_file


@pytest.mark.parametrize("rnn_type", ["gru", "s5"])
def test_ippo_rnn_runs(rnn_type, tmp_path):
    result = subprocess.run(
        [
            sys.executable,
            "baselines/IPPO/ippo_rnn.py",
            "--config-name=ippo_rnn_predator_prey_grid",
            f"RNN_TYPE={rnn_type}",
            "NUM_ENVS=4",
            "NUM_TEST_ENVS=4",
            "NUM_STEPS=16",
            "TOTAL_TIMESTEPS=1280",
            f"SAVE_PATH={tmp_path}",
            f"hydra.run.dir={tmp_path}",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    (returns_file,) = tmp_path.rglob("*_returns.npy")
    returns = np.load(returns_file)
    assert returns.shape == (1, 20)  # (seeds, updates)
    # Episodes last 40 steps and updates 16, so only some updates finish one.
    assert np.isfinite(returns).any()


@pytest.mark.parametrize("rnn_type", ["gru", "s5"])
def test_paper_network_sizes(rnn_type, tmp_path):
    """The Repeat Previous config builds the networks of Lu et al., Table 3."""
    result = subprocess.run(
        [
            sys.executable,
            "baselines/IPPO/ippo_rnn.py",
            "--config-name=ippo_rnn_repeat_previous",
            f"RNN_TYPE={rnn_type}",
            "NUM_ENVS=8",
            "NUM_STEPS=16",
            "UPDATE_EPOCHS=1",
            "TOTAL_TIMESTEPS=128",
            "TEST_DURING_TRAINING=False",
            f"SAVE_PATH={tmp_path}",
            f"hydra.run.dir={tmp_path}",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    (params_file,) = tmp_path.rglob("*.safetensors")
    shapes = {name: value.shape for name, value in load_file(params_file).items()}
    encoder = [(9, 128), (128, 256)]
    actor = [(256, 128), (128, 128), (128, 4)]
    critic = [(256, 128), (128, 128), (128, 1)]
    kernels = [shapes[f"params,Dense_{i},kernel"] for i in range(8)]
    assert kernels == encoder + actor + critic
