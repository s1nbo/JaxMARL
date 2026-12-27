"""A transformer in the memory slot of the graders.

A small decoder in today's usual form: layer norm before attention and before the
feed-forward part, rotary positions (Su et al. 2021), and a causal mask. It reads the
same steps as the GRU and S5, but looks back at them directly instead of keeping a
summary.

The memory it passes on is a cache: the keys and values of the last `window` steps.
A step sees itself and the steps before it, back to the last reset and no further than
`window` steps. Nothing learned depends on the window, so a grader can be used with a
smaller one, which takes less memory when games are followed step by step:

    class Short(Transformer):
        window: int = 100
"""

import flax.linen as nn
import jax
import jax.numpy as jnp

# With these sizes it has about as many parameters as S5 with two layers: 1.3 times
# the GRU at 256 features. The usual sizes (HEADS * width = features, feed-forward
# part 4 times as wide) would have 4 times as many.
LAYERS = 2
HEADS = 4


def head_width(features):
    return max(2, features // (2 * HEADS))


def rotate(x, position):
    """Rotary positions: (batch, time, heads, width) with `position` (time,)."""
    half = x.shape[-1] // 2
    angle = position[:, None] / 10000 ** (jnp.arange(half) / half)
    sin, cos = jnp.sin(angle)[:, None], jnp.cos(angle)[:, None]
    a, b = x[..., :half], x[..., half:]
    return jnp.concatenate([a * cos - b * sin, a * sin + b * cos], -1)


class Attention(nn.Module):
    @nn.compact
    def __call__(self, x, cache, mask):
        """`cache` holds older keys and values. Returns the output and both extended."""
        features = x.shape[-1]
        shape = (HEADS, head_width(features))
        query, key, value = (
            nn.DenseGeneral(shape, name=name)(x) for name in ("query", "key", "value")
        )
        old = cache[0].shape[1]
        key, value = (
            jnp.concatenate([c, new], 1) for c, new in zip(cache, (key, value))
        )
        # Only distances matter to rotary positions, so they can count from the cache
        position = jnp.arange(key.shape[1], dtype=jnp.float32)
        score = jnp.einsum(
            "bqhd,bkhd->bhqk", rotate(query, position[old:]), rotate(key, position)
        )
        score = jnp.where(mask[:, None], score / jnp.sqrt(shape[1]), -1e30)
        y = jnp.einsum("bhqk,bkhd->bqhd", nn.softmax(score), value)
        return nn.DenseGeneral(features, axis=(-2, -1), name="out")(y), (key, value)


class Transformer(nn.Module):
    window: int = 1000  # no game here is longer

    @nn.compact
    def __call__(self, carry, x):
        x, resets = (a.swapaxes(0, 1) for a in x)
        caches, usable = carry
        old, new = usable.shape[1], x.shape[1]
        # How many resets came before a step, or at it. Steps with the same number
        # belong together, and a step with a reset already belongs to the new game.
        game = jnp.cumsum(resets, 1)
        games = jnp.pad(game, ((0, 0), (old, 0)))
        usable = jnp.pad(usable, ((0, 0), (0, new)), constant_values=True)
        back = jnp.arange(old, old + new)[:, None] - jnp.arange(old + new)
        mask = (back >= 0) & (back < self.window)
        mask = mask & usable[:, None] & (game[:, :, None] == games[:, None])

        kept = []
        for cache in caches:
            y, cache = Attention()(nn.LayerNorm()(x), cache, mask)
            x = x + y
            y = nn.gelu(nn.Dense(x.shape[-1])(nn.LayerNorm()(x)))
            x = x + nn.Dense(x.shape[-1])(y)
            kept.append(jax.tree.map(lambda a: a[:, new:], cache))
        usable = (usable & (games == game[:, -1:]))[:, new:]
        return (kept, usable), x.swapaxes(0, 1)

    @classmethod
    def initialize_carry(cls, batch, features, window=None):
        window = cls.window if window is None else window
        empty = jnp.zeros((batch, window, HEADS, head_width(features)))
        return [(empty, empty)] * LAYERS, jnp.zeros((batch, window), bool)

    @classmethod
    def initialize_whole(cls, batch, features):
        """No room for older steps: for whole games, read in one call."""
        return cls.initialize_carry(batch, features, 0)
