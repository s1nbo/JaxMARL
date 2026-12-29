"""Replay saved positions many times to estimate their true expected outcome.

Three truths per position, for the player whose view is graded:

hands   All hands stay as they are and only future luck is redrawn. This is the
        best possible answer for a grader that sees all cards.
view    What the player cannot see is redrawn too, and each deal counts by how
        likely the others' past moves are under it. This is the best possible
        answer for a grader that has seen everything the player has seen.
hints   Like `view`, but every deal that fits the hints counts equally. Simpler,
        and wrong when the others' moves say something about the hidden cards.

Players with memory (`memory_player.MemoryPolicy`) go on with what they remember. In
`hands` that is what they really saw. In the other two the player's own memory stays,
and the others remember the game as it would have looked with the redrawn cards.
"""

import jax
import jax.numpy as jnp

from gradelab.rollout import expected_outcome, masked, play_out


def _finish(game, policy, key, worlds, player, mem=(), new=False):
    finals = play_out(game, policy, key, worlds, mem, new)
    y = jax.vmap(expected_outcome(game))(finals)[:, player]
    # variance of the mean, so evaluation can subtract the replay noise
    return y.mean(), y.var(ddof=1) / y.shape[0]


def look_back(game, policy, past, actions, length, world, player):
    """The past, had `player` held `world`'s cards.

    Returns (log probability of the others' moves, all memories before `length`).
    """
    states = game.rewrite_past(past, actions, length, world, player)
    steps = jnp.arange(actions.shape[0])
    mem = ()
    if hasattr(policy, "start"):
        mem, every = policy.read_past(game, states, length)

    def one(t, gs, action):
        who = game.current_player(gs)
        if hasattr(policy, "start"):
            logits = every[t, who]
        else:
            logits = policy(game.observe(gs, who))
        logits = masked(logits, game.legal_actions(gs))
        logp = jax.nn.log_softmax(logits)[action]
        return jnp.where((t < length) & (who != player), logp, 0.0)

    return jax.vmap(one)(steps, states, actions).sum(), mem


def move_log_likelihood(game, policy, past, actions, length, world, player):
    return look_back(game, policy, past, actions, length, world, player)[0]


def truths(game, policy, key, past, actions, t, player, *, replays, deals, deal_batch):
    """All truths for position `t` of one recorded game."""
    now = jax.tree.map(lambda x: x[t], past)
    k_hands, k_deal, k_pick, k_view, k_hints = jax.random.split(key, 5)
    k1, k2 = jax.random.split(k_hands)
    worlds = jax.vmap(game.resample_chance, (0, None))(
        jax.random.split(k1, replays), now
    )
    uses_moves = hasattr(game, "rewrite_past")
    if uses_moves and deals < replays:
        raise ValueError("deals must be at least replays")

    # The memories that go with each world; () if the player has none
    mem = mems = ()
    if hasattr(policy, "start"):
        if not uses_moves:
            raise ValueError("a player with memory needs a game with rewrite_past")
        mem, _ = policy.read_past(game, past, t)
        mem = jax.tree.map(lambda x: jnp.repeat(x[None], replays, 0), mem)

    def finish(key, worlds, mem):
        return _finish(game, policy, key, worlds, player, mem, t == 0)

    out = {}
    out["hands"], out["hands_noise"] = finish(k2, worlds, mem)

    deals = deals if uses_moves else replays
    worlds, ok = jax.vmap(game.resample_hidden, (0, None, None))(
        jax.random.split(k_deal, deals), now, player
    )
    out["deals_ok"] = ok.all()
    if uses_moves:
        logw, mems = jax.lax.map(
            lambda w: look_back(game, policy, past, actions, t, w, player),
            worlds,
            batch_size=deal_batch,
        )
    first = jax.tree.map(lambda x: x[:replays], (worlds, mems))
    out["hints"], out["hints_noise"] = finish(k_hints, *first)

    if uses_moves:
        w = jax.nn.softmax(jnp.where(ok, logw, -jnp.inf))
        out["effective_deals"] = 1.0 / (w**2).sum()
        pick = jax.random.categorical(k_pick, jnp.log(w), shape=(replays,))
        chosen = jax.tree.map(lambda x: x[pick], (worlds, mems))
        out["view"], out["view_noise"] = finish(k_view, *chosen)
    return out
