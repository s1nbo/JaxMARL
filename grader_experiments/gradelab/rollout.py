"""Play games with a policy. A policy is `logits = policy(obs)` for one player."""

import jax
import jax.numpy as jnp


def masked(logits, legal):
    return jnp.where(legal, logits, -1e10)


def random_policy(game):
    return lambda obs: jnp.zeros(game.num_actions)


def act(game, policy, key, gs):
    logits = masked(
        policy(game.observe(gs, game.current_player(gs))), game.legal_actions(gs)
    )
    return jax.random.categorical(key, logits)


def play_recorded(game, policy, key):
    """One game from the start. Returns (states, actions, length, final state).

    states[t] is the position before actions[t]; entries from `length` on
    repeat the finished game.
    """
    k0, k1 = jax.random.split(key)

    def body(gs, k):
        ka, ks = jax.random.split(k)
        action = act(game, policy, ka, gs)
        done = game.is_done(gs)
        nxt, _ = game.step(ks, gs, action)
        return nxt, (gs, action, ~done)

    final, (states, actions, alive) = jax.lax.scan(
        body, game.reset(k0), jax.random.split(k1, game.max_steps)
    )
    return states, actions, alive.sum(), final


def play_out(game, policy, key, gs):
    """Finish a batch of games (leading axis) and return the final states.

    Stops as soon as the slowest game in the batch is over.
    """
    n = jax.tree.leaves(gs)[0].shape[0]

    def one(k, g):
        ka, ks = jax.random.split(k)
        return game.step(ks, g, act(game, policy, ka, g))[0]

    def body(c):
        i, g = c
        keys = jax.random.split(jax.random.fold_in(key, i), n)
        return i + 1, jax.vmap(one)(keys, g)

    def cond(c):
        return (c[0] < game.max_steps) & ~jax.vmap(game.is_done)(c[1]).all()

    return jax.lax.while_loop(cond, body, (0, gs))[1]
