"""Replay saved positions many times to estimate their true expected outcome.

Three truths per position, for the player whose view is graded:

hands   All hands stay as they are and only future luck is redrawn. This is the
        best possible answer for a grader that sees all cards.
view    What the player cannot see is redrawn too, and each deal counts by how
        likely the others' past moves are under it. This is the best possible
        answer for a grader that has seen everything the player has seen.
hints   Like `view`, but every deal that fits the hints counts equally. Simpler,
        and wrong when the others' moves say something about the hidden cards.
"""

import jax
import jax.numpy as jnp

from gradelab.rollout import masked, play_out


def _finish(game, policy, key, worlds, player):
    finals = play_out(game, policy, key, worlds)
    y = jax.vmap(game.outcome)(finals)[:, player]
    # variance of the mean, so evaluation can subtract the replay noise
    return y.mean(), y.var(ddof=1) / y.shape[0]


def move_log_likelihood(game, policy, past, actions, length, world, player):
    """Log probability of the others' moves had `player` held `world`'s cards."""
    states = game.rewrite_past(past, actions, length, world, player)

    def one(t, gs, action):
        who = game.current_player(gs)
        logits = masked(policy(game.observe(gs, who)), game.legal_actions(gs))
        logp = jax.nn.log_softmax(logits)[action]
        return jnp.where((t < length) & (who != player), logp, 0.0)

    return jax.vmap(one)(jnp.arange(actions.shape[0]), states, actions).sum()


def truths(game, policy, key, past, actions, t, player, *, replays, deals, deal_batch):
    """All truths for position `t` of one recorded game."""
    now = jax.tree.map(lambda x: x[t], past)
    k_hands, k_deal, k_pick, k_view, k_hints = jax.random.split(key, 5)
    k1, k2 = jax.random.split(k_hands)
    worlds = jax.vmap(game.resample_chance, (0, None))(
        jax.random.split(k1, replays), now
    )
    out = {}
    out["hands"], out["hands_noise"] = _finish(game, policy, k2, worlds, player)

    uses_moves = hasattr(game, "rewrite_past")
    if uses_moves and deals < replays:
        raise ValueError("deals must be at least replays")
    deals = deals if uses_moves else replays
    worlds, ok = jax.vmap(game.resample_hidden, (0, None, None))(
        jax.random.split(k_deal, deals), now, player
    )
    out["deals_ok"] = ok.all()
    first = jax.tree.map(lambda x: x[:replays], worlds)
    out["hints"], out["hints_noise"] = _finish(game, policy, k_hints, first, player)

    if uses_moves:
        logw = jax.lax.map(
            lambda w: move_log_likelihood(game, policy, past, actions, t, w, player),
            worlds,
            batch_size=deal_batch,
        )
        w = jax.nn.softmax(jnp.where(ok, logw, -jnp.inf))
        out["effective_deals"] = 1.0 / (w**2).sum()
        pick = jax.random.categorical(k_pick, jnp.log(w), shape=(replays,))
        chosen = jax.tree.map(lambda x: x[pick], worlds)
        out["view"], out["view_noise"] = _finish(game, policy, k_view, chosen, player)
    return out
