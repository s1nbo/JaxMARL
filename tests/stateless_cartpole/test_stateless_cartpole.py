import gymnax
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxmarl import make


def balance(state):
    """A simple controller that uses the hidden velocities."""
    x, x_dot, angle, angle_dot = state.physics
    return (angle + 0.5 * angle_dot + 0.05 * x + 0.1 * x_dot > 0).astype(int)


def test_transitions_match_gymnax():
    env = make("stateless_cartpole")
    reference, params = gymnax.make("CartPole-v1")
    key = jax.random.PRNGKey(0)
    _, ref_state = reference.reset_env(key, params)
    _, state = env.reset(key)
    names = ("x", "x_dot", "theta", "theta_dot")
    state = state.replace(physics=jnp.array([getattr(ref_state, n) for n in names]))
    actions = np.random.default_rng(0).integers(2, size=200)
    for steps, action in enumerate(actions, start=1):
        _, ref_state, _, ref_done, _ = reference.step_env(
            key, ref_state, action, params
        )
        obs, state, _, dones, _ = env.step_env(key, state, {"agent_0": action})
        expected = np.array([getattr(ref_state, n) for n in names])
        np.testing.assert_allclose(state.physics, expected, atol=1e-5)
        np.testing.assert_allclose(obs["agent_0"][:2], expected[[0, 2]], atol=1e-5)
        assert bool(dones["__all__"]) == bool(ref_done)
        if ref_done:
            break
    assert 5 < steps < 200  # the random policy dropped the pole


@pytest.mark.parametrize("max_steps", [200, 600])
def test_balanced_episode_returns_one(max_steps):
    env = make("stateless_cartpole", max_steps=max_steps)

    def step(state, key):
        _, state, reward, dones, _ = env.step_env(
            key, state, {"agent_0": balance(state)}
        )
        return state, (reward["agent_0"], dones["__all__"])

    key = jax.random.PRNGKey(0)
    _, state = env.reset(key)
    _, (rewards, dones) = jax.lax.scan(step, state, jax.random.split(key, max_steps))
    assert not dones[:-1].any() and dones[-1]
    np.testing.assert_allclose(rewards.sum(), 1.0, atol=1e-4)


def test_noise_is_added_to_the_observation_only():
    env = make("stateless_cartpole", noise_sigma=0.1)
    keys = jax.random.split(jax.random.PRNGKey(0), 4000)
    obs, state = jax.vmap(env.reset)(keys)
    noise = obs["agent_0"][:, :2] - state.physics[:, jnp.array([0, 2])]
    # The angle's limit of 0.42 clips almost nothing at this noise level.
    np.testing.assert_allclose(noise.mean(axis=0), 0, atol=0.01)
    np.testing.assert_allclose(noise.std(axis=0), 0.1, atol=0.01)
    assert jnp.abs(state.physics).max() <= 0.05


def test_observation_has_previous_action_and_start_flag():
    env = make("stateless_cartpole")
    key = jax.random.PRNGKey(0)
    obs, state = env.reset(key)
    np.testing.assert_array_equal(obs["agent_0"][2:], [0, 0, 1])
    obs, _, _, _, _ = env.step_env(key, state, {"agent_0": 1})
    np.testing.assert_array_equal(obs["agent_0"][2:], [0, 1, 0])
