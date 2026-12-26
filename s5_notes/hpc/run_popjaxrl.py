"""Run the paper authors' own script on current JAX, without changing their files.

python run_popjaxrl.py POPJAXRL_DIR OUT_DIR [UPDATES]

popjaxrl has no licence, so none of its code is kept here: it is imported from a
separate clone. Their `run_popgym.py` sets the config and seeds. This script only
restores names that newer versions of JAX and gymnax removed, and saves the scores.
UPDATES shortens the run for a trial; the full run has 228. Only S5 is supported, as
their GRU needs an older Flax.
"""

import functools
import os
import runpy
import sys
import typing

import chex
import gymnax.environments
import gymnax.wrappers.purerl as purerl
import jax
import jax.numpy as jnp
import numpy as np

repo, out_dir = sys.argv[1:3]
updates = int(sys.argv[3]) if len(sys.argv) > 3 else None

jnp.DeviceArray = jax.Array
for name, value in {
    "Optional": typing.Optional,
    "Tuple": typing.Tuple,
    "Union": typing.Union,
    "partial": functools.partial,
    "chex": chex,
    "environment": gymnax.environments.environment,
    "spaces": gymnax.environments.spaces,
}.items():
    if not hasattr(purerl, name):
        setattr(purerl, name, value)

sys.path.insert(0, repo)

if updates is not None:
    import algorithms.ppo_s5

    make_train = algorithms.ppo_s5.make_train

    def make_short_train(config):
        steps = updates * config["NUM_ENVS"] * config["NUM_STEPS"]
        return make_train({**config, "TOTAL_TIMESTEPS": steps})

    algorithms.ppo_s5.make_train = make_short_train


def save_returns(_, info):
    """Replaces their final `jnp.save`, which writes a pickled dictionary."""
    path = os.path.join(out_dir, "popjaxrl_s5_returns.npy")
    np.save(path, np.asarray(info["s5"]["out"]))  # (seeds, updates)


jnp.save = save_returns
sys.argv = ["run_popgym.py", "--num-runs", os.environ.get("NUM_RUNS", "8")]
sys.argv += ["--env", "RepeatPreviousHard", "--arch", "s5"]
runpy.run_path(os.path.join(repo, "run_popgym.py"), run_name="__main__")
