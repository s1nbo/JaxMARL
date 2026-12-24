"""Longest road: the longest trail (no edge used twice) in one player's roads."""

import jax
import jax.numpy as jnp

from .board import EDGE_NODES

MAX_ROADS = 15
# Partial trails kept per length. tests/catan/test_roads.py searches for road
# networks that need many; the most it finds is well below this.
FRONTIER = 256


def longest_road(mine, blocked, needed=True):
    """Length of the longest trail.

    Args:
        mine: bool[72], edges holding this player's roads (at most 15).
        blocked: bool[54], nodes holding another player's building. A trail may
            end there but not pass through.
        needed: when False the search is skipped and 0 is returned.
    """
    idx = jnp.nonzero(mine, size=MAX_ROADS, fill_value=0)[0]
    valid = jnp.arange(MAX_ROADS) < mine.sum()
    ends = jnp.asarray(EDGE_NODES)[idx]
    # Each road appears twice, once per travel direction.
    tail = jnp.concatenate([ends[:, 0], ends[:, 1]])
    head = jnp.concatenate([ends[:, 1], ends[:, 0]])
    road = jnp.tile(jnp.arange(MAX_ROADS), 2)
    ok = jnp.tile(valid, 2)
    follows = (
        (head[:, None] == tail[None, :])
        & (road[:, None] != road[None, :])
        & ok[:, None]
        & ok[None, :]
        & ~blocked[head][:, None]
    )
    # Three edges meet at a node, so a trail has at most two continuations.
    has_next, nxt = jax.lax.top_k(follows.astype(jnp.int32), 2)
    has_next = has_next > 0

    pad = FRONTIER - 2 * MAX_ROADS
    at = jnp.pad(jnp.arange(2 * MAX_ROADS), (0, pad))
    used = jnp.pad(1 << road, (0, pad))
    alive = jnp.pad(ok, (0, pad)) & needed

    def body(carry):
        length, at, used, alive = carry
        to = nxt[at].reshape(-1)
        bit = 1 << road[to]
        prev = jnp.repeat(used, 2)
        good = has_next[at].reshape(-1) & jnp.repeat(alive, 2) & ((prev & bit) == 0)
        keep = jnp.nonzero(good, size=FRONTIER, fill_value=0)[0]
        alive = jnp.arange(FRONTIER) < good.sum()
        return length + 1, to[keep], (prev | bit)[keep], alive

    return jax.lax.while_loop(
        lambda c: c[3].any(), body, (jnp.int32(0), at, used, alive)
    )[0]


def blocked_nodes(node_owner, player):
    return (node_owner >= 0) & (node_owner != player)
