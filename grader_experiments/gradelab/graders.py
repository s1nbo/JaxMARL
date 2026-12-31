"""The graders and their training. Works on arrays; knows nothing about games.

Every learned grader is trained on the same games to predict the final outcome
at every step. They differ only in what they may read:

score          the current score itself, no training
score_fit      learned from current score and turn number only
position       what the player sees now
history_X      everything the player has seen so far, read by memory module X
               (history_gru and history_transformer are built in, see
               models/memory.py to add others)
full           what the player sees now plus all hands

A name may carry a label, as in position+small, so that several graders that read the
same can stand side by side. `sizes` in the settings gives a named grader its own width.

A name may carry its own learning rate, as in history_gru@0.0003. Rates named together
are trained on the same games, which are made only once.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import optax

from gradelab.models import memory
from gradelab.models.nets import Grader

DEFAULTS = dict(
    hidden=256,
    lr=1e-3,
    rounds=100,
    games_per_round=512,
    epochs=2,
    batch_games=64,
    names=("score_fit", "position", "history_gru", "full"),
    memory={},
    sizes={},
    trim=False,  # leave out the steps after the longest game of a round; saves time
)


class Games(NamedTuple):
    """A batch of whole games, each from one player's seat."""

    full: jax.Array  # (games, time, full_dim); the first obs_dim are the own view
    score: jax.Array  # (games, time), divided by the outcome scale
    alive: jax.Array  # (games, time), False once the game is over
    outcome: jax.Array  # (games,), divided by the outcome scale


def split_rate(name, usual=None):
    """ "position@0.0003" -> ("position", 0.0003); without a rate, the usual one."""
    name, _, rate = name.partition("@")
    return name, float(rate) if rate else usual


def kind(name):
    """What the grader reads, without its label and its rate."""
    return split_rate(name)[0].partition("+")[0]


def inputs(name, games, obs_dim):
    name = kind(name)
    if name == "score_fit":
        time = jnp.arange(games.score.shape[1]) / games.score.shape[1]
        return jnp.stack([games.score, jnp.broadcast_to(time, games.score.shape)], -1)
    x = games.full if name == "full" else games.full[..., :obs_dim]
    return x.astype(jnp.float32)


def make_net(name, cfg):
    name, _ = split_rate(name)
    core, hidden = None, cfg.get("sizes", {}).get(name, cfg["hidden"])
    name = kind(name)
    if name.startswith("history_"):
        paths = {**memory.BUILT_IN, **cfg["memory"]}
        core = memory.load(paths[name.removeprefix("history_")])
    elif name not in ("score_fit", "position", "full"):
        raise ValueError(f"Unknown grader {name}")
    return Grader(core, hidden)


def predict(name, params, cfg, games, obs_dim):
    """(games, time), divided by the outcome scale."""
    if name == "score":
        return games.score
    return make_net(name, cfg).apply(params[name], inputs(name, games, obs_dim))


def trim(games, block=128):
    """Cut off steps at which no game is running any more, in blocks.

    No loss changes: graders do not look ahead, and steps after the end do not count.
    Blocks, because every new length has to be compiled.
    """
    longest = int(games.alive.sum(1).max())
    time = min(-(-longest // block) * block, games.alive.shape[1])
    return Games(*(x[:, :time] for x in games[:3]), games.outcome)


def train_graders(cfg, make_games, obs_dim, seed, log=print):
    """`make_games(key, n) -> Games` supplies new games. Returns {name: params}."""
    k_init, k_games, k_order = jax.random.split(jax.random.PRNGKey(seed), 3)
    names, n_games = cfg["names"], cfg["games_per_round"]
    if cfg["trim"] and any(split_rate(n)[0] == "score_fit" for n in names):
        raise ValueError("score_fit reads the turn as a share of the untrimmed length")
    batches = n_games // cfg["batch_games"]
    steps = cfg["rounds"] * cfg["epochs"] * batches
    tx = {}
    for name in names:
        lr = split_rate(name, cfg["lr"])[1]
        tx[name] = optax.chain(
            optax.clip_by_global_norm(1.0),
            optax.adam(optax.cosine_decay_schedule(lr, steps)),
        )
    games = make_games(jax.random.fold_in(k_games, 0), n_games)
    one = jax.tree.map(lambda x: x[:1], games)
    params, opt = {}, {}
    kinds = list(dict.fromkeys(split_rate(name)[0] for name in names))
    for name in names:
        # the same start at every rate
        k = jax.random.fold_in(k_init, kinds.index(split_rate(name)[0]))
        params[name] = make_net(name, cfg).init(k, inputs(name, one, obs_dim))
        opt[name] = tx[name].init(params[name])

    def loss_fn(p, name, g):
        err = make_net(name, cfg).apply(p, inputs(name, g, obs_dim))
        err = (err - g.outcome[:, None]) ** 2
        return (err * g.alive).sum() / g.alive.sum()

    @jax.jit
    def train_round(params, opt, games, key):
        def step(c, idx):
            params, opt = c
            g = jax.tree.map(lambda x: x[idx], games)
            new_p, new_o, losses = {}, {}, {}
            for name in names:
                losses[name], grad = jax.value_and_grad(loss_fn)(params[name], name, g)
                up, new_o[name] = tx[name].update(grad, opt[name])
                new_p[name] = optax.apply_updates(params[name], up)
            return (new_p, new_o), losses

        order = jax.vmap(lambda k: jax.random.permutation(k, n_games))(
            jax.random.split(key, cfg["epochs"])
        )
        order = order[:, : batches * cfg["batch_games"]]
        order = order.reshape(-1, cfg["batch_games"])
        (params, opt), losses = jax.lax.scan(step, (params, opt), order)
        # the first pass over a round's games is on games not trained on yet
        return params, opt, jax.tree.map(lambda x: x[:batches].mean(), losses)

    for r in range(cfg["rounds"]):
        if r:
            games = make_games(jax.random.fold_in(k_games, r), n_games)
        if cfg["trim"]:
            games = trim(games)
        params, opt, losses = train_round(
            params, opt, games, jax.random.fold_in(k_order, r)
        )
        if r % max(1, cfg["rounds"] // 10) == 0 or r == cfg["rounds"] - 1:
            log({"round": r, **{k: round(float(v), 5) for k, v in losses.items()}})
    return params
