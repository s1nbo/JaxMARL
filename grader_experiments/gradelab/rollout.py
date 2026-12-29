"""Play games with a policy.

A policy is `logits = policy(obs)` for one player, or a `memory_player.MemoryPolicy`,
which also carries a memory for every seat from one position to the next.
"""

import jax
import jax.numpy as jnp


def masked(logits, legal):
    return jnp.where(legal, logits, -1e10)


def expected_outcome(game):
    """What a finished game is worth when positions are given their true value.

    This is the outcome, except in a game that adds luck to it at the very end.
    """
    return getattr(game, "expected_outcome", game.outcome)


def random_policy(game):
    return lambda obs: jnp.zeros(game.num_actions)


def start_memory(game, policy):
    """The memories of one new game; () for a policy that has none."""
    return policy.start(game) if hasattr(policy, "start") else ()


def act(game, policy, key, gs, mem=(), first=False):
    """Returns (action, memories after reading the position).

    `first` clears the memories before they are used, as at the start of a game.
    """
    who = game.current_player(gs)
    if hasattr(policy, "start"):
        mem, logits = policy.read(game, mem, gs, first)
        logits = logits[who]
    else:
        logits = policy(game.observe(gs, who))
    logits = masked(logits, game.legal_actions(gs))
    return jax.random.categorical(key, logits), mem


def play_recorded(game, policy, key):
    """One game from the start. Returns (states, actions, length, final state).

    states[t] is the position before actions[t]; entries from `length` on
    repeat the finished game.
    """
    k0, k1 = jax.random.split(key)

    def body(c, x):
        gs, mem = c
        k, t = x
        ka, ks = jax.random.split(k)
        action, mem = act(game, policy, ka, gs, mem, t == 0)
        done = game.is_done(gs)
        nxt, _ = game.step(ks, gs, action)
        return (nxt, mem), (gs, action, ~done)

    keys = jax.random.split(k1, game.max_steps)
    (final, _), (states, actions, alive) = jax.lax.scan(
        body,
        (game.reset(k0), start_memory(game, policy)),
        (keys, jnp.arange(game.max_steps)),
    )
    return states, actions, alive.sum(), final


def play_out(game, policy, key, gs, mem=(), new=False):
    """Finish a batch of games (leading axis) and return the final states.

    `mem` holds each game's memories from before its position, and `new` says that
    the games are at their first position, where there is nothing to remember yet.
    Stops as soon as the slowest game in the batch is over.
    """
    n = jax.tree.leaves(gs)[0].shape[0]

    def one(k, g, m, first):
        ka, ks = jax.random.split(k)
        action, m = act(game, policy, ka, g, m, first)
        return game.step(ks, g, action)[0], m

    def body(c):
        i, g, m = c
        keys = jax.random.split(jax.random.fold_in(key, i), n)
        first = new & (i == 0)
        return i + 1, *jax.vmap(one, (0, 0, 0, None))(keys, g, m, first)

    def cond(c):
        return (c[0] < game.max_steps) & ~jax.vmap(game.is_done)(c[1]).all()

    return jax.lax.while_loop(cond, body, (0, gs, mem))[1]
