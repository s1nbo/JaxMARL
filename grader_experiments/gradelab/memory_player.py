"""A player with memory: IPPO with a recurrent network and shared weights.

Same game loop, losses and settings as `gradelab.player`. The network is that of
baselines/IPPO/ippo_rnn.py: one layer, the memory, then the heads for moves and value.
The memory is any module that fits the slot of the graders (gradelab/models/memory.py),
so S5 and the GRU can be used in the same way.

Every seat has its own memory. It reads the seat's view at every position of the game,
also when another player moves, and is cleared before the first position of a game.
"""

from pathlib import Path
from typing import Any, NamedTuple

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.linen.initializers import constant, orthogonal
from flax.training.train_state import TrainState

from gradelab import player
from gradelab.models import memory
from gradelab.rollout import masked

DEFAULTS = {**player.DEFAULTS, "hidden": 256, "memory": memory.BUILT_IN["gru"]}


class MemoryActorCritic(nn.Module):
    """x is (observations, resets), both (time, rows, ...). Returns the new memory too."""

    num_actions: int
    memory: Any
    hidden: int = 256

    @nn.compact
    def __call__(self, carry, x):
        def dense(n, scale):
            return nn.Dense(n, kernel_init=orthogonal(scale), bias_init=constant(0.0))

        obs, resets = x
        x = nn.relu(dense(self.hidden, np.sqrt(2))(obs))
        carry, x = self.memory()(carry, (x, resets))
        logits = dense(self.num_actions, 0.01)(nn.relu(dense(self.hidden, 2)(x)))
        value = dense(1, 1.0)(nn.relu(dense(self.hidden, 2)(x)))
        return carry, logits, value.squeeze(-1)

    def start(self, rows):
        return self.memory.initialize_carry(rows, self.hidden)


def make_net(game, cfg):
    cfg = {**DEFAULTS, **cfg}
    return MemoryActorCritic(
        game.num_actions, memory.load(cfg["memory"]), cfg["hidden"]
    )


def read(net, params, game, mem, gs, first):
    """All seats read the current position of a batch of games.

    `mem` has one row per seat, seats of a game next to each other. `first` marks
    games that have just begun. Returns (mem, logits, value), the last two shaped
    (games, seats, ...).
    """
    seats = game.num_players
    see_all = jax.vmap(jax.vmap(game.observe, (None, 0)), (0, None))
    obs = see_all(gs, jnp.arange(seats))
    x = obs.reshape(1, -1, game.obs_dim), jnp.repeat(first, seats)[None]
    mem, logits, value = net.apply(params, mem, x)
    n = len(first)
    return mem, logits.reshape(n, seats, -1), value.reshape(n, seats), obs


class MemoryPolicy(NamedTuple):
    """The trained player for `gradelab.rollout` and `gradelab.truth`.

    Works on one game, callers add the batching. A game's memories have one row per
    seat.
    """

    net: MemoryActorCritic
    params: Any

    def start(self, game):
        return self.net.start(game.num_players)

    def read(self, game, mem, gs, first):
        """All seats read the position. Returns (mem, logits of every seat)."""
        one = jax.tree.map(lambda x: x[None], gs)
        first = jnp.asarray(first)[None]
        mem, logits, _, _ = read(self.net, self.params, game, mem, one, first)
        return mem, logits[0]

    def read_past(self, game, states, length):
        """All seats read positions 0 to `length` - 1 of `states` (leading time axis).

        Returns (memories before position `length`, logits (time, seats, actions)).
        Logits from `length` on have no meaning, and neither have the memories if
        `length` is 0: the caller must then clear them.
        """
        seats = jnp.arange(game.num_players)
        see_all = jax.vmap(jax.vmap(game.observe, (None, 0)), (0, None))
        obs = see_all(states, seats)
        time = obs.shape[0]
        # Move the past to the end of the sequence, so that the memories that come out
        # last are those before `length`. The reset at the first position of the game
        # wipes out whatever was read before it.
        empty = time - length
        first = jnp.arange(time) == empty
        resets = jnp.broadcast_to(first[:, None], obs.shape[:2])
        x = jnp.roll(obs, empty, axis=0), resets
        mem, logits, _ = self.net.apply(self.params, self.start(game), x)
        return mem, jnp.roll(logits, -empty, axis=0)


def as_policy(game, cfg, params):
    return MemoryPolicy(make_net(game, cfg), params)


class Step(NamedTuple):
    first: jax.Array  # (envs,), the game began at this position
    obs: jax.Array  # (envs, players, obs_dim)
    legal: jax.Array  # (envs, actions), for the player to act
    acting: jax.Array  # (envs, players), one-hot
    action: jax.Array  # (envs,)
    log_prob: jax.Array  # (envs,)
    value: jax.Array  # (envs, players)
    reward: jax.Array  # (envs, players)
    done: jax.Array  # (envs,)


def make_update(game, cfg):
    net = make_net(game, cfg)
    n_env, seats = cfg["num_envs"], game.num_players
    envs = jnp.arange(n_env)

    def env_step(carry, _):
        ts, gs, ret, key, mem, first = carry
        key, ka, ks, kr = jax.random.split(key, 4)
        mem, logits, value, obs = read(net, ts.params, game, mem, gs, first)
        who = jax.vmap(game.current_player)(gs)
        legal = jax.vmap(game.legal_actions)(gs)
        logits = masked(logits[envs, who], legal)
        action = jax.random.categorical(ka, logits)
        logp = jax.nn.log_softmax(logits)[envs, action]
        nxt, reward = jax.vmap(game.step)(jax.random.split(ks, n_env), gs, action)
        done = jax.vmap(game.is_done)(nxt)
        ret = ret + reward
        ended = jnp.where(done[:, None], ret, 0.0).sum(0)
        fresh = jax.vmap(game.reset)(jax.random.split(kr, n_env))
        nxt = jax.tree.map(
            lambda a, b: jnp.where(done.reshape((-1,) + (1,) * (a.ndim - 1)), a, b),
            fresh,
            nxt,
        )
        ret = jnp.where(done[:, None], 0.0, ret)
        acting = jax.nn.one_hot(who, seats)
        step = Step(first, obs, legal, acting, action, logp, value, reward, done)
        return (ts, nxt, ret, key, mem, done), (step, ended, done.sum())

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

    def loss_fn(params, mem, batch):
        s, adv, target = batch
        time, n = s.done.shape
        # Read the steps again as one sequence, from the memory they started with
        x = s.obs.reshape(time, n * seats, -1), jnp.repeat(s.first, seats, axis=1)
        _, logits, value = net.apply(params, mem, x)
        logits = logits.reshape(time, n, seats, -1)
        value = value.reshape(time, n, seats)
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
        before = carry[4]
        carry, (steps, ended, n_done) = jax.lax.scan(
            env_step, carry, None, cfg["num_steps"]
        )
        ts, gs, ret, key, mem, first = carry
        _, _, last_value, _ = read(net, ts.params, game, mem, gs, first)
        adv = advantages(steps, last_value)
        batch = (steps, adv, adv + steps.value)

        def epoch(c, _):
            ts, key = c
            key, k = jax.random.split(key)
            order = jax.random.permutation(k, n_env).reshape(cfg["num_minibatches"], -1)

            def minibatch(ts, idx):
                mb = jax.tree.map(lambda x: x[:, idx], batch)
                rows = (idx[:, None] * seats + jnp.arange(seats)).reshape(-1)
                start = jax.tree.map(lambda x: x[rows], before)
                grads = jax.grad(loss_fn)(ts.params, start, mb)
                return ts.apply_gradients(grads=grads), None

            return (jax.lax.scan(minibatch, ts, order)[0], key), None

        (ts, key), _ = jax.lax.scan(epoch, (ts, key), None, cfg["update_epochs"])
        return (ts, gs, ret, key, mem, first), (ended.sum(0), n_done.sum())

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
    n_env = cfg["num_envs"]
    k_init, k_env, key = jax.random.split(jax.random.PRNGKey(seed), 3)
    one = jnp.zeros((1, 1, game.obs_dim)), jnp.zeros((1, 1), bool)
    ts = TrainState.create(
        apply_fn=net.apply,
        params=net.init(k_init, net.start(1), one),
        tx=optax.chain(
            optax.clip_by_global_norm(cfg["max_grad_norm"]),
            optax.adam(cfg["lr"], eps=1e-5),
        ),
    )

    def start(done):
        # Games in progress are not saved; a resumed run starts new ones
        gs = jax.vmap(game.reset)(
            jax.random.split(jax.random.fold_in(k_env, done), n_env)
        )
        returns = jnp.zeros((n_env, game.num_players))
        return gs, returns, net.start(n_env * game.num_players), jnp.ones(n_env, bool)

    return player.run_updates(update, ts, key, start, cfg, out_dir)
