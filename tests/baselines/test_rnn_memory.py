import subprocess
import sys

import pytest


@pytest.mark.parametrize("rnn_type", ["gru", "s5"])
@pytest.mark.parametrize("task", ["predator_prey_grid", "repeat_previous"])
@pytest.mark.parametrize(
    "script, config",
    [
        ("IPPO/ippo_rnn.py", "ippo_rnn"),
        ("MAPPO/mappo_rnn.py", "mappo_homogenous_rnn"),
    ],
)
def test_training_runs(script, config, task, rnn_type, tmp_path):
    result = subprocess.run(
        [
            sys.executable,
            f"baselines/{script}",
            f"--config-name={config}_{task}",
            f"++RNN_TYPE={rnn_type}",
            "NUM_ENVS=8",
            "NUM_TEST_ENVS=4",
            "NUM_STEPS=16",
            "UPDATE_EPOCHS=1",
            "TOTAL_TIMESTEPS=2560",
            f"SAVE_PATH={tmp_path}",
            f"hydra.run.dir={tmp_path}",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert list(tmp_path.rglob("*.safetensors"))
