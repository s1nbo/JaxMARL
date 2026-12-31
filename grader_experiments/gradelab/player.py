"""The no-memory player: IPPO with a feed-forward network and shared weights.

Same network, losses and default settings as baselines/IPPO/ippo_ff_hanabi.py.
Differences: it talks to the `Game` interface, so it also plays Catan; it saves
checkpoints and can resume; it logs to a file instead of wandb.
"""

import json
import time
from functools import partial
from pathlib import Path
from typing import NamedTuple

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import serialization
from flax.linen.initializers import constant, orthogonal
from flax.training.train_state import TrainState

from gradelab.rollout import masked

DEFAULTS = dict(
    hidden=512,
    lr=5e-4,
    num_envs=1024,
    num_steps=128,
    total_timesteps=1e9,
    update_epochs=4,
    num_minibatches=4,
    gamma=0.99,
    gae_lambda=0.95,
    clip_eps=0.2,
    ent_coef=0.01,
    vf_coef=0.5,
    max_grad_norm=0.5,
    # Steps over which a game's extra training reward (`game.shaping`) fades to zero.
    # 0 leaves it out. The outcome that graders predict never contains it.
    shaping_steps=0,
    # Stop at the first save whose latest updates average this many points per game,
    # for a player that still has something to learn. None trains to the end.
    stop_at_return=None,
    updates_per_save=50,
)


class ActorCritic(nn.Module):
    num_actions: int
    hidden: int = 512

    @nn.compact
    def __call__(self, obs):
        def dense(n, scale):
            return nn.Dense(n, kernel_init=orthogonal(scale), bias_init=constant(0.0))

        x = nn.relu(dense(self.hidden, np.sqrt(2))(obs))
        logits = dense(self.num_actions, 0.01)(nn.relu(dense(self.hidden, 2)(x)))
        value = dense(1, 1.0)(nn.relu(dense(self.hidden, 2)(x)))
        return logits, value.squeeze(-1)


class Step(NamedTuple):
    obs: jax.Array  # (envs, players, obs_dim)
    legal: jax.Array  # (envs, actions), for the player to act
    acting: jax.Array  # (envs, players), one-hot
    action: jax.Array  # (envs,)
    log_prob: jax.Array  # (envs,)
    value: jax.Array  # (envs, players)
    reward: jax.Array  # (envs, players)
    done: jax.Array  # (envs,)


def shaping_weight(cfg, optimiser_steps):
    """Falls in a straight line from 1 to 0 over the first `shaping_steps` steps."""
    updates = optimiser_steps // (cfg["update_epochs"] * cfg["num_minibatches"])
    steps = updates * cfg["num_envs"] * cfg["num_steps"]
    return jnp.maximum(1.0 - steps / cfg["shaping_steps"], 0.0)


def make_update(game, cfg):
    net = ActorCritic(game.num_actions, cfg["hidden"])
    players = jnp.arange(game.num_players)
    see_all = jax.vmap(jax.vmap(game.observe, (None, 0)), (0, None))
    n_env = cfg["num_envs"]
    if cfg["shaping_steps"] and not hasattr(game, "shaping"):
        raise ValueError("shaping_steps is set, but this game has no extra reward")

    def env_step(carry, _):
        ts, gs, ret, key = carry
        key, ka, ks, kr = jax.random.split(key, 4)
        obs = see_all(gs, players)
        logits, value = net.apply(ts.params, obs)
        who = jax.vmap(game.current_player)(gs)
        legal = jax.vmap(game.legal_actions)(gs)
        logits = masked(logits[jnp.arange(n_env), who], legal)
        action = jax.random.categorical(ka, logits)
        logp = jax.nn.log_softmax(logits)[jnp.arange(n_env), action]
        nxt, reward = jax.vmap(game.step)(jax.random.split(ks, n_env), gs, action)
        done = jax.vmap(game.is_done)(nxt)
        ret = ret + reward
        ended = jnp.where(done[:, None], ret, 0.0).sum(0)
        if cfg["shaping_steps"]:  # after `ret`, so the log shows the plain return
            reward = reward + shaping_weight(cfg, ts.step) * jax.vmap(game.shaping)(nxt)
        fresh = jax.vmap(game.reset)(jax.random.split(kr, n_env))
        nxt = jax.tree.map(
            lambda a, b: jnp.where(done.reshape((-1,) + (1,) * (a.ndim - 1)), a, b),
            fresh,
            nxt,
        )
        ret = jnp.where(done[:, None], 0.0, ret)
        acting = jax.nn.one_hot(who, game.num_players)
        step = Step(obs, legal, acting, action, logp, value, reward, done)
        return (ts, nxt, ret, key), (step, ended, done.sum())

    def advantages(steps, last_value):
        def back(carry, s):
            gae, nxt = carry
            alive = (1.0 - s.done)[:, None]
            delta = s.reward + cfg["gamma"] * nxt * alive - s.value
            gae = delta + cfg["gamma"] * cfg["gae_lambda"] * alive * gae
            return (gae, s.value), gae

        zero = jnp.zeros_like(last_value)
        _, adv = jax.lax.scan(back, (zero, last_value), steps, reverse=True)
        return adv

    def loss_fn(params, batch):
        s, adv, target = batch
        logits, value = net.apply(params, s.obs)
        # The acting player's row; the others can only pass and learn no action
        logits = (logits * s.acting[..., None]).sum(-2)
        logp_all = jax.nn.log_softmax(masked(logits, s.legal))
        logp = jnp.take_along_axis(logp_all, s.action[..., None], -1).squeeze(-1)
        entropy = -(jnp.exp(logp_all) * jnp.where(s.legal, logp_all, 0.0)).sum(-1)

        clipped = s.value + (value - s.value).clip(-cfg["clip_eps"], cfg["clip_eps"])
        v_loss = 0.5 * jnp.maximum((value - target) ** 2, (clipped - target) ** 2)

        a = (adv * s.acting).sum(-1)
        a = (a - a.mean()) / (a.std() + 1e-8)
        ratio = jnp.exp(logp - s.log_prob)
        bounded = ratio.clip(1 - cfg["clip_eps"], 1 + cfg["clip_eps"])
        pi_loss = -jnp.minimum(ratio * a, bounded * a)
        return (
            pi_loss.mean()
            + cfg["vf_coef"] * v_loss.mean()
            - cfg["ent_coef"] * entropy.mean()
        )

    def update(carry, _):
        carry, (steps, ended, n_done) = jax.lax.scan(
            env_step, carry, None, cfg["num_steps"]
        )
        ts, gs, ret, key = carry
        _, last_value = net.apply(ts.params, see_all(gs, players))
        adv = advantages(steps, last_value)
        batch = (steps, adv, adv + steps.value)

        def epoch(c, _):
            ts, key = c
            key, k = jax.random.split(key)
            order = jax.random.permutation(k, n_env).reshape(cfg["num_minibatches"], -1)

            def minibatch(ts, idx):
                mb = jax.tree.map(lambda x: x[:, idx], batch)
                return ts.apply_gradients(grads=jax.grad(loss_fn)(ts.params, mb)), None

            return (jax.lax.scan(minibatch, ts, order)[0], key), None

        (ts, key), _ = jax.lax.scan(epoch, (ts, key), None, cfg["update_epochs"])
        return (ts, gs, ret, key), (ended.sum(0), n_done.sum())

    return net, update


def train_player(game, cfg, seed, out_dir):
    """Train, or resume from the last save in `out_dir`. Returns the parameters."""
    unknown = set(cfg) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"Unknown player settings: {unknown}")
    cfg = {**DEFAULTS, **cfg}
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    net, update = make_update(game, cfg)
    k_init, k_env, key = jax.random.split(jax.random.PRNGKey(seed), 3)
    ts = TrainState.create(
        apply_fn=net.apply,
        params=net.init(k_init, jnp.zeros(game.obs_dim)),
        tx=optax.chain(
            optax.clip_by_global_norm(cfg["max_grad_norm"]),
            optax.adam(cfg["lr"], eps=1e-5),
        ),
    )

    def start(done):
        # Games in progress are not saved; a resumed run starts new ones
        gs = jax.vmap(game.reset)(
            jax.random.split(jax.random.fold_in(k_env, done), cfg["num_envs"])
        )
        return gs, jnp.zeros((cfg["num_envs"], game.num_players))

    return run_updates(update, ts, key, start, cfg, out_dir)


def run_updates(update, ts, key, start, cfg, out_dir):
    """Call `update` until enough steps are done, saving now and then.

    `start(done)` returns what `update` carries besides `ts` and `key`, which stand
    first and fourth in its carry: (ts, games, returns so far, key, ...).
    """
    per_update = cfg["num_envs"] * cfg["num_steps"]
    total = max(1, int(cfg["total_timesteps"] // per_update))
    done, ckpt = 0, out_dir / "player.msgpack"
    if ckpt.exists():
        done, ts, key = serialization.from_bytes((0, ts, key), ckpt.read_bytes())
        if done < total:
            print(f"resuming player after {done}/{total} updates")

    @partial(jax.jit, static_argnums=1)
    def chunk(carry, n):
        return jax.lax.scan(update, carry, None, n)

    gs, returns, *more = start(done)
    carry = (ts, gs, returns, key, *more)
    while done < total:
        n = min(cfg["updates_per_save"], total - done)
        begin = time.time()
        carry, (ended, n_games) = jax.block_until_ready(chunk(carry, n))
        done += n
        row = {
            "steps": done * per_update,
            "mean_return": float(ended[-10:, 0].sum() / max(n_games[-10:].sum(), 1)),
            "steps_per_second": round(n * per_update / (time.time() - begin)),
        }
        print(row, flush=True)
        with open(out_dir / "player_log.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        if cfg.get("stop_at_return") and row["mean_return"] >= cfg["stop_at_return"]:
            print(f"strong enough after {done}/{total} updates", flush=True)
            done = total  # saved like this, so that a second call does not go on
        tmp = ckpt.with_suffix(".tmp")
        tmp.write_bytes(serialization.to_bytes((done, carry[0], carry[3])))
        tmp.replace(ckpt)
    return carry[0].params


def as_policy(game, cfg, params):
    net = ActorCritic(game.num_actions, {**DEFAULTS, **cfg}["hidden"])
    return lambda obs: net.apply(params, obs)[0]
