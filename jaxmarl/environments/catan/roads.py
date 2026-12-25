"""Longest road: the longest trail (no edge used twice) in one player's roads."""

import jax
import jax.numpy as jnp

from .board import EDGE_NODES

MAX_ROADS = 15
# Partial trails kept per length. tests/catan/test_roads.py searches for road
# networks that need many; the most it finds is well below this.
FRONTIER = 256
# Almost every search fits in this many, which is tried first because it is faster.
SMALL_FRONTIER = 64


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

    # A longest trail can be taken to start at a dead end, a junction or a blocked
    # node: elsewhere the next road could be added in front, unless the trail is
    # closed, and then it can start at any of its nodes. That leaves rings without
    # such a node. They start at a road with a lower index than both neighbours.
    roads = jnp.arange(MAX_ROADS)
    behind = (ends[None] == tail[:, None, None]).any(2) & valid
    behind = behind & (road[:, None] != roads)  # [direction, other road]
    around = behind | jnp.roll(behind, MAX_ROADS, axis=0)  # at either end
    ring = ~(around & (roads < road[:, None])).any(1)
    ring = ring & (jnp.arange(2 * MAX_ROADS) < MAX_ROADS)  # one direction is enough
    start = ok & ((behind.sum(1) != 1) | blocked[tail] | ring)

    def search(size, run):
        """Longest trail, and whether more than `size` partial trails came up."""
        first = jnp.nonzero(start, size=size, fill_value=0)[0]

        def body(carry):
            length, at, used, alive, overflow = carry
            to = nxt[at].reshape(-1)
            bit = 1 << road[to]
            prev = jnp.repeat(used, 2)
            good = has_next[at].reshape(-1) & jnp.repeat(alive, 2)
            good = good & ((prev & bit) == 0)
            keep = jnp.nonzero(good, size=size, fill_value=0)[0]
            count = good.sum()
            overflow = overflow | (count > size)
            alive = (jnp.arange(size) < count) & ~overflow
            return length + 1, to[keep], (prev | bit)[keep], alive, overflow

        alive = (jnp.arange(size) < start.sum()) & run
        carry = (jnp.int32(0), first, 1 << road[first], alive, start.sum() > size)
        carry = jax.lax.while_loop(lambda c: c[3].any(), body, carry)
        return carry[0], carry[4]

    length, overflow = search(SMALL_FRONTIER, needed)
    full, _ = search(FRONTIER, overflow)
    return jnp.where(overflow, full, length)


def blocked_nodes(node_owner, player):
    return (node_owner >= 0) & (node_owner != player)
