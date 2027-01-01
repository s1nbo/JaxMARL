"""The settings that change one property of the game: luck and hidden cards."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxmarl.environments.catan import Catan
from jaxmarl.environments.catan import catan as C

from .test_catan import main_state


def play_random(env, games=32, steps=250):
    """States (games, time) of random play, and the action before each of them."""

    def one(key):
        def step(state, k):
            k_act, k_step = jax.random.split(k)
            legal = env.legal_actions(state)
            action = jax.random.categorical(k_act, jnp.where(legal, 0.0, -jnp.inf))
            new, _, illegal = env.play(k_step, state, action)
            return new, (new, action, illegal)

        k_reset, k_play = jax.random.split(key)
        return jax.lax.scan(
            step, env.reset(k_reset)[1], jax.random.split(k_play, steps)
        )[1]

    return jax.jit(jax.vmap(one))(jax.random.split(jax.random.PRNGKey(0), games))


def test_the_real_game_is_unchanged():
    """Same key, same game: new settings at their defaults change nothing."""
    env = Catan()
    assert env.obs_size == 858 and env.config()["dice"] == "random"
    state = env.reset(jax.random.PRNGKey(3))[1]
    chance = env.sample_chance(jax.random.PRNGKey(4), state, env.action_id("roll"))
    k_dice = jax.random.split(jax.random.PRNGKey(4), 3)[0]
    np.testing.assert_array_equal(chance.dice, jax.random.randint(k_dice, (2,), 1, 7))
    assert int(chance.pays) == 1


def test_a_doubled_roll_pays_twice_or_nothing():
    env = Catan(dice="double")
    states, actions, illegal = play_random(env)
    assert not illegal.any()
    np.testing.assert_array_equal(states.hands.sum(2) + states.bank, 19)
    rolled = np.asarray(actions == env.action_id("roll"))
    gains = np.asarray(states.last_gain.sum((2, 3)))[rolled]
    short = np.asarray((states.bank == 0).any(-1))[rolled]  # the bank may cut a payment
    assert (gains[~short] % 2 == 0).all() and (gains > 0).any()

    state = main_state(env)
    keys = jax.random.split(jax.random.PRNGKey(0), 4000)
    pays = jax.vmap(lambda k: env.sample_chance(k, state, 0).pays)(keys)
    assert set(np.unique(pays)) == {0, 2}
    assert abs(float(pays.mean()) - 1) < 0.07  # as many cards on average


@pytest.mark.parametrize("P", [2, 3])
def test_known_rolls_follow_the_order_that_players_see(P):
    env = Catan(num_agents=P, dice="known")
    states, actions, _ = play_random(env, games=8)
    rolled = np.asarray(actions == env.action_id("roll"))
    turn, dice = np.asarray(states.turn)[rolled], np.asarray(states.last_dice)[rolled]
    np.testing.assert_array_equal(dice, C.KNOWN_ROLLS[turn % 36])
    totals, counts = np.unique(C.KNOWN_ROLLS.sum(1), return_counts=True)
    assert dict(zip(totals, counts)) == {n: 6 - abs(7 - n) for n in range(2, 13)}
    last = jax.tree.map(lambda x: x[0, -1], states)
    seen = env.observe(last, 1)[env.obs_slices["roll_order"]]
    assert seen.argmax() == last.turn % 36 and seen.sum() == 1
    assert env.observe(last, 0).shape == (env.obs_size,)


@pytest.mark.parametrize("P", [2, 3])
def test_open_cards_show_everything(P):
    env, usual = Catan(num_agents=P, open_cards=True), Catan(num_agents=P)
    states, *_ = play_random(env, games=4, steps=150)
    state = jax.tree.map(lambda x: x[0, -1], states)
    for seat in range(P):
        np.testing.assert_array_equal(
            env.observe(state, seat), usual.observe_full(state, seat)
        )
    assert env.observe_full(state, 0).shape == (env.full_obs_size,)
    same, ok = env.resample_hidden(jax.random.PRNGKey(0), state, 0)
    assert ok and jax.tree.all(jax.tree.map(lambda a, b: (a == b).all(), same, state))


def test_unknown_dice_are_refused():
    with pytest.raises(ValueError, match="dice"):
        Catan(dice="loaded")
