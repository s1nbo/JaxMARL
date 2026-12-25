"""Use a player trained by baselines/IPPO/ippo_ff_catan.py.

That script tests the player against the random and the rule-based player, which
matters in Catan: in self-play somebody nearly always wins, so the mean return
says nothing about strength.
"""

import json
from pathlib import Path

import jax
import jax.numpy as jnp
from flax import serialization


def load_player(game, folder):
    """Returns logits = policy(obs) from a SAVE_DIR of the script."""
    folder = Path(folder)
    trained_on = json.loads((folder / "config.json").read_text())["ENV_KWARGS"]
    for name, value in trained_on.items():
        here = getattr(game.env, name, value)
        # the reward only shapes training, the rules must be the same
        if name != "vp_reward" and here != value:
            raise ValueError(f"player was trained with {name}={value}, not {here}")
    saved = serialization.msgpack_restore((folder / "checkpoint.msgpack").read_bytes())
    # (updates done, train state, key); layers in the order the script makes them
    layers = saved["1"]["params"]["params"]
    layers = jax.tree.map(jnp.asarray, [layers[f"Dense_{i}"] for i in range(3)])
    if layers[0]["kernel"].shape[0] != game.obs_dim:
        raise ValueError("player expects observations of another length")

    def policy(obs):
        for i, layer in enumerate(layers):
            obs = jax.nn.relu(obs) if i else obs
            obs = obs @ layer["kernel"] + layer["bias"]
        return obs

    return policy
