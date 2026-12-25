import jax
import numpy as np
import pytest

from jaxmarl import make


def play(env, policy, seed=0):
    """Run one episode; `policy` maps (step, suits seen so far) to an action."""
    key = jax.random.PRNGKey(seed)
    obs, state = env.reset(key)
    seen, rewards, all_obs = [], [], []
    done = False
    while not done:
        all_obs.append(np.asarray(obs["agent_0"]))
        seen.append(int(all_obs[-1][:4].argmax()))
        action = policy(len(seen) - 1, seen)
        obs, state, reward, dones, _ = env.step_env(key, state, {"agent_0": action})
        rewards.append(float(reward["agent_0"]))
        done = bool(dones["__all__"])
    return np.array(rewards), np.array(all_obs), seen


@pytest.mark.parametrize("num_decks, k", [(1, 4), (2, 32), (3, 64)])
def test_perfect_memory_returns_one(num_decks, k):
    env = make("repeat_previous", num_decks=num_decks, k=k)
    rewards, _, seen = play(env, lambda t, s: s[t - k] if t >= k else 0)
    assert len(rewards) == 52 * num_decks
    assert np.all(rewards[:k] == 0)
    np.testing.assert_allclose(rewards.sum(), 1.0, atol=1e-5)
    # Every suit appears equally often.
    assert np.all(np.bincount(seen) == 13 * num_decks)


def test_wrong_answers_return_minus_one():
    env = make("repeat_previous", num_decks=1, k=4)
    rewards, _, _ = play(env, lambda t, s: (s[t - 4] + 1) % 4 if t >= 4 else 0)
    np.testing.assert_allclose(rewards.sum(), -1.0, atol=1e-5)


def test_observation_has_previous_action_and_start_flag():
    env = make("repeat_previous", num_decks=1, k=4)
    _, obs, _ = play(env, lambda t, s: t % 4)
    assert np.all(obs[0, 4:8] == 0)
    assert np.array_equal(obs[1:, 4:8].argmax(-1), np.arange(len(obs) - 1) % 4)
    assert np.array_equal(obs[:, 8], np.eye(1, len(obs))[0])


def test_step_resets_with_a_new_deck():
    env = make("repeat_previous", num_decks=1, k=4)
    key = jax.random.PRNGKey(0)
    _, state = env.reset(key)
    first_deck = np.asarray(state.suits)
    for _ in range(env.num_cards):
        key, key_step = jax.random.split(key)
        obs, state, _, dones, _ = env.step(key_step, state, {"agent_0": 0})
    assert dones["__all__"]
    assert state.step == 0
    assert obs["agent_0"][8] == 1
    assert not np.array_equal(first_deck, state.suits)
