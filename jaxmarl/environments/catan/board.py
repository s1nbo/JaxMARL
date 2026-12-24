"""Static geometry of the 19-tile Catan board and random board layouts.

Cells use cube coordinates. A corner (node) is identified by the three cells
that meet there and an edge by the two cells it separates, so all index tables
follow from the coordinates alone.
"""

import jax
import jax.numpy as jnp
import numpy as np

NUM_TILES, NUM_NODES, NUM_EDGES, NUM_PORTS = 19, 54, 72, 9
WOOD, BRICK, SHEEP, WHEAT, ORE = range(5)
DESERT = 5
GENERIC_PORT = 5
RESOURCE_NAMES = ("wood", "brick", "sheep", "wheat", "ore")

# Counter-clockwise: E, NE, NW, W, SW, SE.
DIRECTIONS = ((1, -1, 0), (1, 0, -1), (0, 1, -1), (-1, 1, 0), (-1, 0, 1), (0, -1, 1))
# Number tokens in the order of the letters A to R printed on their backs.
TOKENS = np.array([5, 2, 6, 3, 8, 10, 9, 12, 11, 4, 8, 10, 9, 4, 5, 6, 3, 11])
TILE_BAG = np.array(
    [WOOD] * 4 + [BRICK] * 3 + [SHEEP] * 4 + [WHEAT] * 4 + [ORE] * 3 + [DESERT]
)
PORT_BAG = np.array([WOOD, BRICK, SHEEP, WHEAT, ORE] + [GENERIC_PORT] * 4)
# Number of dice combinations out of 36 for each total.
PIPS = np.array([0, 0, 1, 2, 3, 4, 5, 6, 5, 4, 3, 2, 1])


def _add(a, b):
    return tuple(x + y for x, y in zip(a, b))


def _ring(radius):
    """Cells at `radius`, counter-clockwise, starting at the east corner."""
    if radius == 0:
        return [(0, 0, 0)]
    cell, out = (radius, -radius, 0), []
    for side in range(6):
        for _ in range(radius):
            out.append(cell)
            cell = _add(cell, DIRECTIONS[(side + 2) % 6])
    return out


# Tile indices follow the spiral from the east corner inward.
TILE_COORDS = _ring(2) + _ring(1) + _ring(0)


def _corner(cell, i):
    """Corner of `cell` between directions i and i+1."""
    return frozenset(
        (cell, _add(cell, DIRECTIONS[i]), _add(cell, DIRECTIONS[(i + 1) % 6]))
    )


def _build():
    nodes, edges = {}, {}
    tile_nodes = np.zeros((NUM_TILES, 6), np.int32)
    for t, cell in enumerate(TILE_COORDS):
        for i in range(6):
            tile_nodes[t, i] = nodes.setdefault(_corner(cell, i), len(nodes))
    for cell in TILE_COORDS:
        for i in range(6):
            pair = (nodes[_corner(cell, (i - 1) % 6)], nodes[_corner(cell, i)])
            edges.setdefault(tuple(sorted(pair)), len(edges))
    assert len(nodes) == NUM_NODES and len(edges) == NUM_EDGES

    # Missing neighbours point one past the end, at a padding entry.
    node_tiles = np.full((NUM_NODES, 3), NUM_TILES, np.int32)
    node_edges = np.full((NUM_NODES, 3), NUM_EDGES, np.int32)
    node_neighbors = np.full((NUM_NODES, 3), NUM_NODES, np.int32)
    for n in range(NUM_NODES):
        ts = [t for t in range(NUM_TILES) if n in tile_nodes[t]]
        node_tiles[n, : len(ts)] = ts
        es = [(e, a if b == n else b) for (a, b), e in edges.items() if n in (a, b)]
        node_edges[n, : len(es)] = [e for e, _ in es]
        node_neighbors[n, : len(es)] = [m for _, m in es]

    # Walk the coast counter-clockwise; ports sit on it with gaps 3, 3, 4.
    coast = []
    for cell in _ring(2):
        out = [i for i in range(6) if _add(cell, DIRECTIONS[i]) not in TILE_COORDS]
        start = next(i for i in out if (i - 1) % 6 not in out)
        coast += [
            (nodes[_corner(cell, (i - 1) % 6)], nodes[_corner(cell, i)])
            for i in ((start + k) % 6 for k in range(len(out)))
        ]
    assert len(coast) == 30
    port_nodes = [
        coast[(PORT_OFFSET + 10 * k + g) % 30] for k in range(3) for g in (0, 3, 6)
    ]
    edge_nodes = np.array(list(edges), np.int32)
    return (
        tile_nodes,
        edge_nodes,
        node_tiles,
        node_edges,
        node_neighbors,
        np.array(port_nodes),
    )


PORT_OFFSET = 8
TILE_NODES, EDGE_NODES, NODE_TILES, NODE_EDGES, NODE_NEIGHBORS, PORT_NODES = _build()

# Spiral tile orders for each of the six starting corners.
SPIRALS = np.array(
    [
        [(2 * c + i) % 12 for i in range(12)]
        + [12 + (c + i) % 6 for i in range(6)]
        + [18]
        for c in range(6)
    ]
)


def random_layout(key, number_placement):
    """Return tile_resource[19], tile_number[19] (0 on the desert), port_type[9]."""
    k_tile, k_num, k_port = jax.random.split(key, 3)
    resource = jax.random.permutation(k_tile, jnp.asarray(TILE_BAG))
    port = jax.random.permutation(k_port, jnp.asarray(PORT_BAG))
    if number_placement == "spiral":
        order = jnp.asarray(SPIRALS)[jax.random.randint(k_num, (), 0, 6)]
        tokens = jnp.asarray(TOKENS)
    else:
        order = jnp.arange(NUM_TILES)
        tokens = jax.random.permutation(k_num, jnp.asarray(TOKENS))
    is_land = resource[order] != DESERT
    slot = jnp.clip(jnp.cumsum(is_land) - 1, 0, 17)
    number = (
        jnp.zeros(NUM_TILES, jnp.int32)
        .at[order]
        .set(jnp.where(is_land, tokens[slot], 0))
    )
    return resource.astype(jnp.int32), number, port.astype(jnp.int32)
