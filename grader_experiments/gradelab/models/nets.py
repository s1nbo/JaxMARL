"""Grader networks. They see arrays only and know nothing about any game.

Input (batch, time, features), output (batch, time): the predicted outcome,
divided by the game's outcome scale. All share encoder and head sizes, so the
middle layer is the only difference between them.
"""

from typing import Any

import flax.linen as nn
import jax.numpy as jnp


class Grader(nn.Module):
    memory: Any = None  # a memory module class, or None for a grader without one
    hidden: int = 256

    @nn.compact
    def __call__(self, x):
        x = nn.relu(nn.LayerNorm()(nn.Dense(self.hidden)(x)))
        if self.memory is None:
            x = nn.relu(nn.LayerNorm()(nn.Dense(self.hidden)(x)))
        else:
            batch, time = x.shape[:2]
            # One whole game per sequence, so the state never needs a reset
            resets = jnp.zeros((time, batch), bool)
            start = self.memory.initialize_carry(batch, self.hidden)
            _, y = self.memory()(start, (x.swapaxes(0, 1), resets))
            x = nn.LayerNorm()(y.swapaxes(0, 1))
        x = nn.relu(nn.Dense(self.hidden)(x))
        return nn.Dense(1, kernel_init=nn.initializers.zeros)(x).squeeze(-1)
