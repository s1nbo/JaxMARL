import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxmarl.networks.s5 import StackedS5, resettable_scan

T, B, F, SSM_SIZE, N_LAYERS = 24, 3, 8, 16, 2


@pytest.fixture(scope="module")
def setup():
    key_x, key_r, key_h, key_p = jax.random.split(jax.random.PRNGKey(0), 4)
    model = StackedS5(SSM_SIZE, N_LAYERS)
    x = jax.random.normal(key_x, (T, B, F))
    resets = jax.random.bernoulli(key_r, 0.2, (T, B))
    zeros = StackedS5.initialize_carry(B, SSM_SIZE, N_LAYERS)
    carry = jax.random.normal(key_h, zeros.shape, zeros.dtype)
    params = model.init(key_p, zeros, (x, resets))
    return jax.jit(lambda h, x, r: model.apply(params, h, (x, r))), carry, x, resets


def test_scan_matches_sequential_recurrence():
    rng = np.random.default_rng(0)
    P = 5
    a = rng.uniform(0.5, 0.99, P) * np.exp(1j * rng.uniform(-1, 1, P))
    bu = rng.normal(size=(T, B, P)) + 1j * rng.normal(size=(T, B, P))
    carry = rng.normal(size=(B, P)) + 0j
    resets = rng.random((T, B)) < 0.2

    expected, state = [], carry
    for t in range(T):
        state = a * np.where(resets[t][:, None], 0, state) + bu[t]
        expected.append(state)

    states = resettable_scan(*map(jnp.asarray, (a, bu, carry, resets)))
    np.testing.assert_allclose(states, np.stack(expected), rtol=1e-4, atol=1e-5)


def test_rollout_matches_training_pass(setup):
    """Stepping one timestep at a time (acting) equals one full pass (learning)."""
    apply, carry, x, resets = setup
    full_carry, full = apply(carry, x, resets)
    h, steps = carry, []
    for t in range(T):
        h, y = apply(h, x[t : t + 1], resets[t : t + 1])
        steps.append(y[0])
    np.testing.assert_allclose(jnp.stack(steps), full, atol=1e-4)
    np.testing.assert_allclose(h, full_carry, atol=1e-4)


def test_reset_discards_history(setup):
    """After a reset, outputs equal those of a fresh sequence starting there."""
    apply, carry, x, _ = setup
    t = 10
    resets = jnp.zeros((T, B), bool).at[t].set(True)
    _, y = apply(carry, x, resets)
    _, fresh = apply(jnp.zeros_like(carry), x[t:], resets[t:].at[0].set(False))
    np.testing.assert_allclose(y[t:], fresh, atol=1e-4)


def test_carry_is_used_without_reset(setup):
    apply, carry, x, _ = setup
    no_resets = jnp.zeros((T, B), bool)
    _, y = apply(carry, x, no_resets)
    _, y_zero = apply(jnp.zeros_like(carry), x, no_resets)
    assert not np.allclose(y[0], y_zero[0], atol=1e-2)
