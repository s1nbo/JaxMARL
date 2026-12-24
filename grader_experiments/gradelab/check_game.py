"""Checks any game must pass before the graders can use it.

from gradelab.check_game import check_game
check_game(MyGame())        # raises AssertionError with the reason
"""

import jax
import jax.numpy as jnp
import numpy as np

from gradelab.rollout import play_recorded, random_policy


def _same(a, b):
    return all(
        np.array_equal(np.asarray(x), np.asarray(y), equal_nan=True)
        for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b))
    )


def check_game(game, num_games=32, seed=0):
    key = jax.random.PRNGKey(seed)
    policy = random_policy(game)
    k_play, k_rest = jax.random.split(key)
    states, actions, lengths, finals = jax.jit(
        jax.vmap(lambda k: play_recorded(game, policy, k))
    )(jax.random.split(k_play, num_games))

    done = jax.vmap(game.is_done)(finals)
    assert bool(done.all()), "a game was not over after max_steps"

    # Stepping a finished game changes nothing and pays nothing
    keys = jax.random.split(k_rest, num_games)
    legal = jax.vmap(game.legal_actions)(finals)
    again, reward = jax.vmap(game.step)(keys, finals, jnp.argmax(legal, axis=1))
    assert _same(again, finals), "stepping a finished game changed it"
    assert not np.asarray(reward).any(), "stepping a finished game paid a reward"
    assert reward.shape == (num_games, game.num_players)

    outcome = np.asarray(jax.vmap(game.outcome)(finals))
    assert outcome.shape == (num_games, game.num_players)
    assert np.isfinite(outcome).all() and np.abs(outcome).max() <= game.outcome_scale

    # One random unfinished position per game, seen by a random player
    t = (jax.random.uniform(k_rest, (num_games,)) * lengths).astype(int)
    pos = jax.tree.map(lambda x: x[jnp.arange(num_games), t], states)
    assert bool(jax.vmap(game.legal_actions)(pos).any(axis=1).all()), "no legal move"
    me = jax.random.randint(k_rest, (num_games,), 0, game.num_players)

    obs = jax.vmap(game.observe)(pos, me)
    full = jax.vmap(game.observe_full)(pos, me)
    assert obs.shape == (num_games, game.obs_dim), "observe has the wrong length"
    assert full.shape == (num_games, game.full_dim), "observe_full: wrong length"
    assert np.isfinite(np.asarray(full)).all(), "observe_full has NaN or inf"
    assert _same(full[:, : game.obs_dim], obs), "observe_full must start with observe"

    # Hidden cards: the player's own view must not move, the full view must
    fresh, ok = jax.jit(jax.vmap(game.resample_hidden))(keys, pos, me)
    assert bool(ok.all()), "resample_hidden found no valid deal"
    assert _same(jax.vmap(game.observe)(fresh, me), obs), (
        "resample_hidden changed what the player sees"
    )
    hidden_moved = not _same(jax.vmap(game.observe_full)(fresh, me), full)

    # Chance: nobody's view and no hand may move
    luck = jax.jit(jax.vmap(game.resample_chance))(keys, pos)
    for p in range(game.num_players):
        who = jnp.full((num_games,), p)
        assert _same(
            jax.vmap(game.observe_full)(luck, who),
            jax.vmap(game.observe_full)(pos, who),
        ), "resample_chance changed a hand or a view"

    # Restoring: same position, same keys, same result
    a = jnp.argmax(jax.vmap(game.legal_actions)(pos), axis=1)
    copy = jax.tree.map(lambda x: jnp.asarray(np.asarray(x)), pos)
    assert _same(
        jax.vmap(game.step)(keys, pos, a), jax.vmap(game.step)(keys, copy, a)
    ), "a saved and restored position plays differently"

    return {
        "games": num_games,
        "mean_length": float(lengths.mean()),
        "max_length": int(lengths.max()),
        "max_steps": game.max_steps,
        "mean_outcome": float(outcome.mean()),
        "hidden_cards_moved": hidden_moved,
    }
