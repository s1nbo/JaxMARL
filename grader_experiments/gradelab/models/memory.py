"""The memory slot of the history graders.

A memory module is called exactly like ScannedRNN in JaxMARL's recurrent
baselines, so one S5 module can serve both. What it must provide:

    Module()                                    no required arguments
    Module.initialize_carry(batch, features)    static; any pytree, any dtypes
    __call__(carry, (x, resets))                returns (carry, y)

x is (time, batch, features), y has the same shape, resets is (time, batch)
and True means: clear the state BEFORE reading this step's input. The carry is
only ever passed back in, so it can be a list of complex arrays, one per layer.
Its shapes must not change from call to call.

Optional: a static initialize_whole(batch, features), the start for reading whole games
in one call. The carry that call returns is thrown away, so a module whose carry is
large, such as the transformer's, can start with a smaller one.

To add a module, name it in the config; no code here has to change:

    graders:
      memory: {s5: "my_package.my_file:MyS5"}
      names: [position, history_gru, history_s5, full]

Run check_memory(MyS5) first. It tests resets, carry-over and causality.
"""

import functools
import importlib

import flax.linen as nn
import jax
import jax.numpy as jnp


class GRU(nn.Module):
    """ScannedRNN from baselines/IPPO/ippo_rnn.py."""

    @functools.partial(
        nn.scan,
        variable_broadcast="params",
        in_axes=0,
        out_axes=0,
        split_rngs={"params": False},
    )
    @nn.compact
    def __call__(self, carry, x):
        ins, resets = x
        carry = jnp.where(resets[:, None], self.initialize_carry(*ins.shape), carry)
        return nn.GRUCell(features=ins.shape[1])(carry, ins)

    @staticmethod
    def initialize_carry(batch, features):
        return jnp.zeros((batch, features))


BUILT_IN = {
    "gru": "gradelab.models.memory:GRU",
    "transformer": "gradelab.models.transformer:Transformer",
}


def load(path):
    module, name = path.split(":")
    return getattr(importlib.import_module(module), name)


def start_whole(cls, batch, features):
    """The carry for reading whole games in one call."""
    return getattr(cls, "initialize_whole", cls.initialize_carry)(batch, features)


def check_memory(cls, features=8, time=12, batch=3):
    """What any memory module must satisfy. Raises AssertionError if not."""
    key = jax.random.PRNGKey(0)
    m = cls()
    x = jax.random.normal(key, (time, batch, features))
    no = jnp.zeros((time, batch), bool)
    start = cls.initialize_carry(batch, features)
    params = m.init(key, start, (x, no))

    def run(carry, x, resets):
        return m.apply(params, carry, (x, resets))

    def close(a, b):
        return bool(jnp.allclose(a, b, atol=1e-4))

    end, whole = run(start, x, no)
    assert whole.shape == x.shape, "output must be shaped like the input"
    shapes = [jax.tree.map(lambda a: (a.shape, a.dtype), c) for c in (start, end)]
    assert shapes[0] == shapes[1], "the carry changed its shape or type"
    _, at_once = run(start_whole(cls, batch, features), x, no)
    assert close(at_once, whole), "initialize_whole gives another output"
    cut = time // 2
    carry, first = run(start, x[:cut], no[:cut])
    _, second = run(carry, x[cut:], no[cut:])
    assert close(whole, jnp.concatenate([first, second])), (
        "two short calls with the carry passed on differ from one long call"
    )
    _, changed = run(start, x.at[cut:].add(1.0), no)
    assert close(changed[:cut], whole[:cut]), "output depends on future input"
    assert not close(changed[cut:], whole[cut:]), "output ignores its input"
    _, reset = run(start, x, no.at[cut].set(True))
    _, fresh = run(start, x[cut:], no[cut:])
    assert close(reset[cut:], fresh), "a reset must clear the state before the input"
    assert not close(whole[cut:], fresh), "the module remembers nothing"
