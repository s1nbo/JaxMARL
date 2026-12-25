"""Longest road against a plain depth-first search, and its size limit."""

import random

import jax
import jax.numpy as jnp
import numpy as np

from jaxmarl.environments.catan import roads
from jaxmarl.environments.catan.board import (
    EDGE_NODES,
    NODE_EDGES,
    NUM_EDGES,
    TILE_NODES,
)

EDGES = [tuple(int(n) for n in e) for e in EDGE_NODES]
batched = jax.jit(jax.vmap(roads.longest_road))


def trails_per_length(mine, blocked=()):
    """Number of trails of each length (both directions), by brute force."""
    counts = {}

    def walk(node, used):
        counts[len(used)] = counts.get(len(used), 0) + 1
        if node in blocked:
            return
        for e in NODE_EDGES[node]:
            if e in mine and e not in used:
                a, b = EDGES[e]
                walk(b if a == node else a, used | {e})

    for e in mine:
        a, b = EDGES[e]
        walk(b, frozenset([e]))
        walk(a, frozenset([e]))
    return counts


def random_network(rng, size, parts=1):
    mine = set(rng.sample(range(NUM_EDGES), parts))
    while len(mine) < size:
        nodes = {n for e in mine for n in EDGES[e]}
        options = {int(e) for n in nodes for e in NODE_EDGES[n]} - mine - {NUM_EDGES}
        mine.add(rng.choice(sorted(options)))
    return mine


def test_matches_brute_force():
    rng = random.Random(0)
    masks, blocks, expected = [], [], []
    for _ in range(600):
        mine = random_network(rng, rng.randint(2, 15), parts=rng.randint(1, 2))
        blocked = set(rng.sample(range(54), rng.randint(0, 6)))
        masks.append(np.isin(np.arange(72), list(mine)))
        blocks.append(np.isin(np.arange(54), list(blocked)))
        expected.append(max(trails_per_length(mine, blocked)))
    got = batched(jnp.array(masks), jnp.array(blocks))
    np.testing.assert_array_equal(got, expected)


def test_full_search_takes_over(monkeypatch):
    """With a tiny first search nearly every network needs the full one."""
    monkeypatch.setattr(roads, "SMALL_FRONTIER", 4)
    rng = random.Random(2)
    networks = [random_network(rng, 15) for _ in range(200)]
    masks = jnp.array([np.isin(np.arange(72), list(m)) for m in networks])
    got = jax.vmap(lambda m: roads.longest_road(m, jnp.zeros(54, bool)))(masks)
    np.testing.assert_array_equal(got, [max(trails_per_length(m)) for m in networks])


def test_rings():
    """Rings have no end to start from, which the search handles separately."""
    rings = [
        {e for e, ends in enumerate(EDGES) if set(ends) <= set(corners)}
        for corners in TILE_NODES.tolist()
    ]
    networks = [a | b for a in rings for b in rings]
    masks = jnp.array([np.isin(np.arange(72), list(m)) for m in networks])
    got = batched(masks, jnp.zeros((len(networks), 54), bool))
    np.testing.assert_array_equal(got, [max(trails_per_length(m)) for m in networks])


def test_no_roads():
    assert roads.longest_road(jnp.zeros(72, bool), jnp.zeros(54, bool)) == 0


def test_frontier_is_wide_enough(rounds=4, steps=60):
    """Hill-climb towards road networks with as many trails as possible."""
    rng = random.Random(1)
    worst = 0
    for _ in range(rounds):
        mine = random_network(rng, 15)
        score = max(trails_per_length(mine).values())
        for _ in range(steps):
            new = set(mine) - {rng.choice(sorted(mine))}
            nodes = {n for e in new for n in EDGES[e]}
            options = {int(e) for n in nodes for e in NODE_EDGES[n]} - new - {72}
            new.add(rng.choice(sorted(options)))
            s = max(trails_per_length(new).values())
            if s >= score:
                mine, score = new, s
        worst = max(worst, score)
    assert worst <= roads.FRONTIER * 0.75, worst
    print("most trails of one length:", worst)
