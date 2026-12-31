"""Graders trained on up to millions of different games.

That many games do not fit into memory, so they are made in chunks, always from the same
random key: a grader that sees its games several times gets them played again, move for
move. A grader with fewer games uses the first ones of the same row of games, so all sizes
of one row can learn from one pass over it. Another `row` shares no game with it.

Every size is trained with several numbers of passes over its games (`passes`, at most
`most_games` seen in all). The one with the lowest error on held-out games is kept.
"""

import time
from collections import OrderedDict
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax

from gradelab import graders
from gradelab.rollout import act

DEFAULTS = dict(
    sizes=(4096, 16384, 65536, 262144, 1048576, 4194304),
    passes=(1, 4, 16),
    most_games=4194304,
    rows=("a", "b"),  # graders of different rows have no game in common
    lanes=2048,  # games played side by side
    per_lane=8,  # one after the other in each lane, so that few lanes wait at the end
    block=64,  # steps between two looks whether all games are over
    batch_lanes=16,  # lanes per training step
    lr=1e-3,
    hidden=256,
    wide={},  # {hidden: size}: one more grader, to see if the network is the limit
    held_out=2,  # chunks
)


class Chunk(NamedTuple):
    obs: jax.Array  # (lanes, time, obs_dim) what the seat sees, games back to back
    target: jax.Array  # (lanes, time) how that game ends, divided by the scale
    alive: jax.Array  # (lanes, time) False once the lane's last game is over
    game: jax.Array  # (lanes, time) number of the game in its lane


def game_maker(game, policy, lanes, per_lane, block):
    """Returns make(key) -> Chunk of lanes * per_lane whole games."""

    def deal(key, number):
        k_deal, k_seat = jax.random.split(jax.random.fold_in(key, number))
        return game.reset(k_deal), jax.random.randint(k_seat, (), 0, game.num_players)

    def one_step(carry, key, lane_key):
        gs, seat, number, ends = carry
        k_act, k_step = jax.random.split(key)
        seen = game.observe(gs, seat).astype(jnp.float16)
        nxt, _ = game.step(k_step, gs, act(game, policy, k_act, gs)[0])
        over = game.is_done(nxt)
        won = jnp.where(over, game.outcome(nxt)[seat] / game.outcome_scale, 0.0)
        # games beyond the last one fall outside the array and are dropped
        ends = ends.at[number].add(won, mode="drop")
        fresh = deal(lane_key, number + 1)
        gs, seat = jax.tree.map(lambda a, b: jnp.where(over, a, b), fresh, (nxt, seat))
        out = seen, number, number < per_lane
        return (gs, seat, number + over, ends), out

    @jax.jit
    def on(carry, keys, i):
        def body(carry, t):
            now = jax.vmap(jax.random.fold_in, (0, None))(keys[1], t)
            return jax.vmap(one_step)(carry, now, keys[0])

        carry, out = jax.lax.scan(body, carry, i * block + jnp.arange(block))
        out = jax.tree.map(lambda x: x.swapaxes(0, 1), out)
        return carry, out, (carry[2] >= per_lane).all()

    @jax.jit
    def begin(key):
        keys = jax.vmap(lambda k: jax.random.split(k), out_axes=1)(
            jax.random.split(key, lanes)
        )
        gs, seat = jax.vmap(deal, (0, None))(keys[0], 0)
        ends = jnp.zeros((lanes, per_lane))
        return keys, (gs, seat, jnp.zeros(lanes, int), ends)

    @jax.jit
    def finish(parts, ends):
        obs, number, alive = (jnp.concatenate(x, 1) for x in zip(*parts))
        target = jnp.take_along_axis(ends, jnp.minimum(number, per_lane - 1), 1)
        return Chunk(obs, target, alive, number)

    def make(key):
        keys, carry = begin(key)
        parts, over, i = [], False, 0
        # an even number of blocks, so that the training is compiled for few lengths
        while not over or i % 4:
            carry, part, over = on(carry, keys, i)
            parts.append(part)
            i += 1
        return finish(parts, carry[3])

    return make


def plan(cfg):
    """{(size, passes): chunks to learn from, in order}"""
    chunk = cfg["lanes"] * cfg["per_lane"]
    out = {}
    for n in cfg["sizes"]:
        per_batch = cfg["batch_lanes"] * cfg["per_lane"]
        if n % per_batch or (n > chunk and n % chunk):
            raise ValueError(f"{n} games do not fill whole chunks or batches")
        for p in cfg["passes"]:
            if n * p <= cfg["most_games"]:
                out[n, p] = list(range(max(1, n // chunk))) * p
    if {n for n, _ in out} != set(cfg["sizes"]):
        raise ValueError("most_games is below the largest size")
    return out


def train_row(cfg, make, obs_dim, key, log=print, keep=2):
    """Train all sizes on one row of games. Returns {name: dict(params, error)}.

    `error` is the squared error on held-out games. Names are (size, passes, hidden).
    """
    k_init, k_games, k_held, k_order = jax.random.split(key, 4)
    lanes, per_lane = cfg["lanes"], cfg["per_lane"]
    todo = {(n, p, cfg["hidden"]): c for (n, p), c in plan(cfg).items()}
    for hidden, n in cfg["wide"].items():
        p = max(p for m, p in plan(cfg) if m == n)
        todo[n, p, int(hidden)] = plan(cfg)[n, p]
    tx = optax.chain(optax.clip_by_global_norm(1.0), optax.scale_by_adam())
    width = cfg["batch_lanes"]

    def net(hidden):
        return graders.make_net("position", {"hidden": hidden})

    def errors(p, hidden, obs, target):
        return (net(hidden).apply(p, obs.astype(jnp.float32)) - target) ** 2

    def loss_fn(p, hidden, x):
        err = errors(p, hidden, x.obs, x.target)
        return (err * x.alive).sum() / jnp.maximum(x.alive.sum(), 1)

    @partial(jax.jit, static_argnums=(1, 2))
    def learn(state, hidden, used, steps, chunk, key):
        """One pass over the first `used` lanes of a chunk."""

        def step(c, idx):
            params, opt, i = c
            x = jax.tree.map(lambda x: x[idx], chunk)
            grad = jax.grad(loss_fn)(params, hidden, x)
            up, opt = tx.update(grad, opt)
            lr = cfg["lr"] * 0.5 * (1 + jnp.cos(jnp.pi * i / steps))
            params = jax.tree.map(lambda a, b: a - lr * b, params, up)
            return (params, opt, i + 1), None

        order = jax.random.permutation(key, used).reshape(-1, width)
        return jax.lax.scan(step, state, order)[0]

    @partial(jax.jit, static_argnums=1)
    def held_out_error(p, hidden, x):
        """Summed over positions, a few lanes at a time."""

        def part(x):
            err = errors(p, hidden, x.obs, x.target)
            return (err * x.alive).sum(), x.alive.sum()

        x = jax.tree.map(lambda x: x.reshape(-1, width, *x.shape[1:]), x)
        return jax.tree.map(jnp.sum, jax.lax.map(part, x))

    states, at, first = {}, dict.fromkeys(todo, 0), jnp.zeros((1, 2, obs_dim))
    for name in todo:  # the same start for all of one width
        params = net(name[2]).init(k_init, first)
        states[name] = params, tx.init(params), jnp.zeros((), int)
    chunks, start, made = OrderedDict(), time.time(), 0
    while live := [k for k in todo if at[k] < len(todo[k])]:
        wanted = {todo[k][at[k]] for k in live}
        here = [c for c in chunks if c in wanted]
        if here:
            c = here[0]
        else:
            # follow the grader with most left to do, the others join where they can
            lead = max(live, key=lambda k: len(todo[k]) - at[k])
            c = todo[lead][at[lead]]
            while len(chunks) >= keep:  # first make room
                chunks.popitem(last=False)
            chunks[c] = make(jax.random.fold_in(k_games, c))
            made += 1
            if made in (1, 2, 4) or made % 32 == 0:
                minutes = (time.time() - start) / 60
                log(dict(chunks=made, minutes=round(minutes, 2),
                         length=chunks[c].alive.shape[1]))  # fmt: skip
        chunks.move_to_end(c)
        for k in live:
            used = min(k[0] // per_lane, lanes)
            steps = len(todo[k]) * used // width
            while at[k] < len(todo[k]) and todo[k][at[k]] == c:
                k_now = jax.random.fold_in(jax.random.fold_in(k_order, k[0]), at[k])
                states[k] = learn(states[k], k[2], used, steps, chunks[c], k_now)
                at[k] += 1
        jax.block_until_ready(states)
    chunks.clear()
    held = [make(jax.random.fold_in(k_held, i)) for i in range(cfg["held_out"])]
    out = {}
    for k in todo:
        err, n = np.sum([held_out_error(states[k][0], k[2], x) for x in held], 0)
        out[k] = dict(params=jax.tree.map(np.asarray, states[k][0]), error=err / n)
        log(dict(size=k[0], passes=k[1], hidden=k[2], held_out=round(err / n, 6)))
    log(dict(minutes=round((time.time() - start) / 60, 2), chunks=made))
    return out


def best(trained, size, hidden):
    """(passes, params) with the lowest error on held-out games."""
    mine = {k: v for k, v in trained.items() if k[0] == size and k[2] == hidden}
    k = min(mine, key=lambda k: mine[k]["error"])
    return k[1], mine[k]["params"]
