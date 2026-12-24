"""Two simple players: random, and a rule-based one.

Both have the signature `player(env, key, state) -> action` for the acting
player and work under jit and vmap. The rule-based player only reads what its
seat is allowed to see.
"""

import jax
import jax.numpy as jnp

from . import board as B
from .catan import (
    BANK_TRADES,
    CITY_COST,
    KINDS,
    ROAD_COST,
    ROLL,
    SETTLEMENT_COST,
    SETUP_SETTLEMENT,
    YOP_PAIRS,
)


def random_player(env, key, state):
    """Uniform over the legal actions."""
    legal = env.legal_actions(state)
    return jax.random.categorical(key, jnp.where(legal, 0.0, -jnp.inf))


def rule_player(env, key, state):
    """Give every action a score and take the best legal one.

    Builds whenever it can (city, settlement, development card, then roads
    towards the best free spot), trades with the bank only when that brings its
    next building closer, and robs the tile that hurts opponents most.
    """
    s, p, P = state, state.acting_player, env.num_agents
    hand = s.hands[p]
    pips = jnp.asarray(B.PIPS)[s.tile_number]
    kinds = jax.nn.one_hot(s.tile_resource, 5)
    # Expected cards per node and resource, in 36ths.
    padded = jnp.concatenate([pips[:, None] * kinds, jnp.zeros((1, 5))])
    node_yield = padded[jnp.asarray(B.NODE_TILES)].sum(1)  # [54, 5]
    level = jnp.where(s.node_owner == p, s.node_level, 0)
    income = level @ node_yield

    # Spots are worth their yield, plus a bonus for resources we still lack.
    lacking = jnp.where(income == 0, 1.5, 0.0)
    spot = node_yield.sum(1) + (node_yield > 0) @ lacking
    port = jnp.zeros(B.NUM_NODES).at[jnp.asarray(B.PORT_NODES).ravel()].set(1.0)
    spot = spot + port
    open_spot = jnp.where(env._free_nodes(s), spot, 0.0)
    reachable = (env._touches_road(s, p) & (open_spot > 0)).any()
    can_settle = reachable & ((level == 1).sum() < 5)

    # A road is worth the best spot at its new end, or one step further on.
    beyond = jnp.append(open_spot, 0.0)[jnp.asarray(B.NODE_NEIGHBORS)].max(1)
    known = env._touches_road(s, p) | (s.node_owner == p)
    end = jnp.where(
        known | (s.node_owner >= 0), 0.0, jnp.maximum(open_spot, 0.6 * beyond)
    )
    road = end[jnp.asarray(B.EDGE_NODES)].max(1)

    # What to save for: a city if one is possible and closer, else the next
    # settlement, else a road that leads to one.
    settle_goal = jnp.where(can_settle, SETTLEMENT_COST, ROAD_COST)
    miss = lambda cost: jnp.maximum(cost - hand, 0).sum()  # noqa: E731
    can_city = (level == 1).any() & ((level == 2).sum() < 4)
    city_first = can_city & (miss(CITY_COST) <= miss(settle_goal))
    goal = jnp.where(city_first, CITY_COST, settle_goal)
    need = jnp.maximum(goal - hand, 0)
    spare = hand - goal

    give, get = BANK_TRADES[:, 0], BANK_TRADES[:, 1]
    rates = env.trade_rates(s, p)
    trade = (need[get] > 0) & (spare[give] >= rates[give])

    # Robber: hurt opponents, the leading ones more, and spare ourselves.
    owner = s.node_owner[jnp.asarray(B.TILE_NODES)]
    lvl = s.node_level[jnp.asarray(B.TILE_NODES)]
    threat = 1 + env.public_vp(s) / 5
    weight = jnp.where(owner == p, -2.0, jnp.where(owner >= 0, threat[owner], 0.0))
    harm = (weight * lvl).sum(1) * pips
    seats = (p + jnp.arange(P)) % P
    rob = jnp.where(jnp.arange(P) > 0, 3 * threat[seats], 0.0)
    robber = harm[:, None] + rob
    blocked = (jnp.where(owner == p, lvl, 0).sum(1) * pips)[s.robber] > 0

    # Monopoly: opponents' income is a public hint at what they hold.
    others = jnp.where((s.node_owner >= 0) & (s.node_owner != p), s.node_level, 0)
    mono = (others @ node_yield) * (need > 0)
    pair = jax.nn.one_hot(YOP_PAIRS, 5).sum(1)
    pair_value = jnp.minimum(pair, need).sum(1)

    setup = s.phase == SETUP_SETTLEMENT
    out_of_way = jnp.where(s.phase == ROLL, 0, 500)
    scores = {
        "roll": jnp.full(1, 500.0),
        "end_turn": jnp.zeros(1),
        "buy_dev": jnp.full(1, 300.0),
        "play_knight": jnp.where(blocked, 800.0, 200 + out_of_way)[None],
        "play_road_building": (250.0 + out_of_way)[None],
        "play_year_of_plenty": 100 + out_of_way + 10 * pair_value,
        "play_monopoly": out_of_way - 100 + mono,
        "bank_trade": jnp.where(trade, 600.0, -100.0),
        "discard": 10.0 * spare,
        "move_robber": robber.reshape(-1),
        "build_road": jnp.where(can_settle & ~setup, -50.0, 100.0) + road,
        "build_settlement": 900 + spot,
        "build_city": 1000 + node_yield.sum(1),
        "finish_trading": jnp.zeros(int(env.player_trading)),
        "noop": jnp.zeros(1),
    }
    score = jnp.concatenate([scores[k].astype(jnp.float32) for k in KINDS])
    score = score + 0.1 * jax.random.uniform(key, score.shape)
    return jnp.argmax(jnp.where(env.legal_actions(s), score, -jnp.inf))
