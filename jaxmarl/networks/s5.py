"""Resettable S5 layers, usable in place of a GRU in recurrent policies.

The state space layer and its initialisation are adapted from
https://github.com/lindermanlab/S5 (licence below). The reset-aware scan
implements Eq. 9 and the operator that follows it in Lu et al., "Structured State
Space Models for In-Context Reinforcement Learning" (arXiv:2303.03982).

MIT License

Copyright (c) 2022 Linderman Lab

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

import functools

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np


@functools.lru_cache(maxsize=None)
def _hippo_eigen(ssm_size):
    """Half the eigenvalues, and their eigenvectors, of the normal part of HiPPO-LegS.

    Eigenvalues come in conjugate pairs, so only one of each pair is kept.
    """
    n = np.arange(ssm_size)
    p = np.sqrt(1 + 2 * n)
    hippo = -(np.tril(np.outer(p, p)) - np.diag(n))
    low_rank = np.sqrt(n + 0.5)
    normal = hippo + np.outer(low_rank, low_rank)
    # `normal` is -1/2 I plus a skew-symmetric matrix, so -i times it is Hermitian
    # up to the diagonal, which eigh ignores the imaginary part of.
    eig_imag, vecs = np.linalg.eigh(normal * -1j)
    eig_real = np.full(ssm_size, np.mean(np.diagonal(normal)))
    half = ssm_size // 2
    return eig_real[:half], eig_imag[:half], vecs[:, :half]


def _as_real_pair(x):
    """Store a complex matrix as a real one with a trailing axis of size 2."""
    return jnp.stack((x.real, x.imag), axis=-1).astype(jnp.float32)


def _as_complex(x):
    return x[..., 0] + 1j * x[..., 1]


def resettable_scan(a_bar, bu, carry, resets):
    """Compute x_t = a_bar * x_{t-1} + bu_t in parallel over time.

    Where `resets[t]` is true, x_{t-1} is replaced by zero, which matches the
    order used by `ScannedRNN`: reset first, then consume the input.

    Args:
        a_bar: discretised diagonal state matrix, (P,)
        bu: projected inputs, (T, B, P)
        carry: state before the first step, (B, P)
        resets: episode boundary flags, (T, B)
    Returns:
        states x_1..x_T, (T, B, P)
    """

    def combine(left, right):
        a_l, b_l, reset_l = left
        a_r, b_r, reset_r = right
        keep = ~reset_r[..., None]
        return (
            jnp.where(keep, a_r * a_l, a_r),
            jnp.where(keep, a_r * b_l + b_r, b_r),
            reset_l | reset_r,
        )

    # The carry enters as an extra first element.
    b = jnp.concatenate((carry[None], bu))
    a = jnp.broadcast_to(a_bar, b.shape)
    resets = jnp.concatenate((jnp.zeros_like(resets[:1]), resets)).astype(bool)
    _, states, _ = jax.lax.associative_scan(combine, (a, b, resets))
    return states[1:]


class S5SSM(nn.Module):
    """Diagonal state space model with zero-order hold discretisation."""

    ssm_size: int
    dt_min: float = 0.001
    dt_max: float = 0.1

    @nn.compact
    def __call__(self, carry, x):
        ins, resets = x
        features = ins.shape[-1]
        half = self.ssm_size // 2
        eig_real, eig_imag, vecs = _hippo_eigen(self.ssm_size)
        lecun = nn.initializers.lecun_normal()

        def init_b(key):
            b = lecun(key, (self.ssm_size, features))
            return _as_real_pair(vecs.conj().T @ b)

        def init_c(key):
            c = lecun(key, (features, self.ssm_size, 2))
            return _as_real_pair(_as_complex(c) @ vecs)

        def init_log_step(key):
            low, high = np.log(self.dt_min), np.log(self.dt_max)
            return jax.random.uniform(key, (half,), minval=low, maxval=high)

        lambda_re = self.param(
            "Lambda_re", lambda _: jnp.asarray(eig_real, jnp.float32)
        )
        lambda_im = self.param(
            "Lambda_im", lambda _: jnp.asarray(eig_imag, jnp.float32)
        )
        b_tilde = _as_complex(self.param("B", init_b))
        c_tilde = _as_complex(self.param("C", init_c))
        d = self.param("D", nn.initializers.normal(1.0), (features,))
        step = jnp.exp(self.param("log_step", init_log_step))

        eigenvalues = lambda_re + 1j * lambda_im
        a_bar = jnp.exp(eigenvalues * step)
        b_bar = ((a_bar - 1) / eigenvalues)[:, None] * b_tilde

        states = resettable_scan(a_bar, ins @ b_bar.T, carry, resets)
        # Doubling the real part accounts for the dropped conjugate half.
        return states[-1], 2 * (states @ c_tilde.T).real + d * ins


class StackedS5(nn.Module):
    """Residual S5 layers with the same call signature as `ScannedRNN`.

    Takes a carry of shape (B, carry_size) and time-major `(ins, resets)` of shapes
    (T, B, F) and (T, B). Returns the new carry and outputs of shape (T, B, F).
    All layers share one flat carry, so code written for a GRU carry can reshape and
    shuffle it unchanged.
    """

    ssm_size: int
    n_layers: int

    @nn.compact
    def __call__(self, carry, x):
        y, resets = x
        new_carries = []
        for layer_carry in jnp.split(carry, self.n_layers, axis=-1):
            new_carry, h = S5SSM(self.ssm_size)(layer_carry, (y, resets))
            h = nn.gelu(h)
            h = nn.Dense(y.shape[-1])(h) * nn.sigmoid(nn.Dense(y.shape[-1])(h))
            y = y + h
            new_carries.append(new_carry)
        return jnp.concatenate(new_carries, axis=-1), y

    @staticmethod
    def initialize_carry(batch_size, ssm_size, n_layers):
        return jnp.zeros((batch_size, n_layers * (ssm_size // 2)), jnp.complex64)
