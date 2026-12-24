"""
IPPO for Catan with a feed-forward network that all seats share.

Based on ippo_ff_hanabi.py. What is different, and why:
- One player acts per step and the others can only pass. The actor loss and the
  entropy use the acting player's samples only; the critic learns from all.
- In self-play somebody always wins, so the mean return says nothing about
  strength. The player is tested against the random and the rule-based player.
- Training runs in chunks. After each one the player is tested and saved, and a
  stopped run continues from the last save.
"""

import json
import os
import time
from functools import partial
from typing import NamedTuple

import distrax
import flax.linen as nn
import hydra
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import serialization
from flax.linen.initializers import constant, orthogonal
from flax.training.train_state import TrainState
from omegaconf import OmegaConf

import jaxmarl
import wandb
from jaxmarl.environments.catan import random_player, rule_player


class ActorCritic(nn.Module):
    action_dim: int
    hidden_size: int

    @nn.compact
    def __call__(self, obs, avail_actions):
        def dense(size, scale):
            return nn.Dense(
                size, kernel_init=orthogonal(scale), bias_init=constant(0.0)
            )

        embedding = nn.relu(dense(self.hidden_size, np.sqrt(2))(obs))

        actor = nn.relu(dense(self.hidden_size, 2)(embedding))
        logits = dense(self.action_dim, 0.01)(actor)
        pi = distrax.Categorical(logits=jnp.where(avail_actions, logits, -1e10))

        critic = nn.relu(dense(self.hidden_size, 2)(embedding))
        value = dense(1, 1.0)(critic)
        return pi, jnp.squeeze(value, axis=-1)


class Transition(NamedTuple):
    # All (NUM_STEPS, NUM_ACTORS, ...), where an actor is one seat in one game.
    done: jnp.ndarray
    acting: jnp.ndarray
    action: jnp.ndarray
    value: jnp.ndarray
    reward: jnp.ndarray
    log_prob: jnp.ndarray
    obs: jnp.ndarray
    avail_actions: jnp.ndarray


def batchify(x: dict, agents):
    """{agent: (envs, ...)} -> (agents * envs, ...)"""
    return jnp.concatenate([x[a] for a in agents])


def unbatchify(x, agents):
    return dict(zip(agents, jnp.split(x, len(agents))))


def masked_mean(x, mask):
    return (x * mask).sum() / jnp.maximum(mask.sum(), 1)


def make_env(config):
    return jaxmarl.make(config["ENV_NAME"], **config["ENV_KWARGS"])


def make_update(config, env, network):
    """One PPO update: play NUM_STEPS steps in every game, then learn."""
    num_envs = config["NUM_ENVS"]
    num_actors = env.num_agents * num_envs

    def _env_step(runner_state, _):
        train_state, env_state, last_obs, rng = runner_state
        rng, rng_act, rng_step = jax.random.split(rng, 3)

        avail = batchify(jax.vmap(env.get_legal_moves)(env_state), env.agents)
        seats = jnp.repeat(jnp.arange(env.num_agents), num_envs)
        acting = seats == jnp.tile(env_state.acting_player, env.num_agents)
        obs = batchify(last_obs, env.agents)
        pi, value = network.apply(train_state.params, obs, avail)
        action = pi.sample(seed=rng_act)

        next_obs, env_state, reward, done, info = jax.vmap(env.step)(
            jax.random.split(rng_step, num_envs),
            env_state,
            unbatchify(action, env.agents),
        )
        transition = Transition(
            done=batchify(done, env.agents),
            acting=acting,
            action=action,
            value=value,
            reward=batchify(reward, env.agents),
            log_prob=pi.log_prob(action),
            obs=obs,
            avail_actions=avail,
        )
        stats = (done["__all__"], info["truncated"][:, 0])
        return (train_state, env_state, next_obs, rng), (transition, stats)

    def _get_advantages(carry, transition):
        gae, next_value = carry
        alive = 1 - transition.done
        delta = transition.reward + config["GAMMA"] * next_value * alive
        delta = delta - transition.value
        gae = delta + config["GAMMA"] * config["GAE_LAMBDA"] * alive * gae
        return (gae, transition.value), gae

    def _loss_fn(params, batch):
        traj, gae, targets = batch
        pi, value = network.apply(params, traj.obs, traj.avail_actions)

        # VALUE LOSS, all seats
        value_clipped = traj.value + (value - traj.value).clip(
            -config["CLIP_EPS"], config["CLIP_EPS"]
        )
        value_loss = 0.5 * jnp.maximum(
            jnp.square(value - targets), jnp.square(value_clipped - targets)
        )
        value_loss = value_loss.mean()

        # ACTOR LOSS, acting seats
        mask = traj.acting
        gae = gae - masked_mean(gae, mask)
        gae = gae / (jnp.sqrt(masked_mean(gae**2, mask)) + 1e-8)
        ratio = jnp.exp(pi.log_prob(traj.action) - traj.log_prob)
        clipped = ratio.clip(1 - config["CLIP_EPS"], 1 + config["CLIP_EPS"])
        actor_loss = -masked_mean(jnp.minimum(ratio * gae, clipped * gae), mask)
        entropy = masked_mean(pi.entropy(), mask)

        total = (
            actor_loss + config["VF_COEF"] * value_loss - config["ENT_COEF"] * entropy
        )
        return total, (value_loss, actor_loss, entropy)

    def _update_minibatch(train_state, batch):
        grads, losses = jax.grad(_loss_fn, has_aux=True)(train_state.params, batch)
        return train_state.apply_gradients(grads=grads), losses

    def _update_step(runner_state, _):
        runner_state, (traj, (dones, cut_off)) = jax.lax.scan(
            _env_step, runner_state, None, config["NUM_STEPS"]
        )
        train_state, env_state, last_obs, rng = runner_state

        avail = batchify(jax.vmap(env.get_legal_moves)(env_state), env.agents)
        _, last_value = network.apply(
            train_state.params, batchify(last_obs, env.agents), avail
        )
        _, advantages = jax.lax.scan(
            _get_advantages,
            (jnp.zeros_like(last_value), last_value),
            traj,
            reverse=True,
        )
        # Nothing is recurrent, so single steps can be shuffled.
        batch = (traj, advantages, advantages + traj.value)
        size = config["NUM_STEPS"] * num_actors
        batch = jax.tree.map(lambda x: x.reshape((size,) + x.shape[2:]), batch)

        def _update_epoch(carry, _):
            train_state, rng = carry
            rng, rng_perm = jax.random.split(rng)
            order = jax.random.permutation(rng_perm, size)
            order = order.reshape((config["NUM_MINIBATCHES"], -1))
            # Pick each minibatch inside the loop: a shuffled copy of all the
            # data would need twice the memory.
            train_state, losses = jax.lax.scan(
                lambda ts, i: _update_minibatch(
                    ts, jax.tree.map(lambda x: x[i], batch)
                ),
                train_state,
                order,
            )
            return (train_state, rng), losses

        (train_state, rng), losses = jax.lax.scan(
            _update_epoch, (train_state, rng), None, config["UPDATE_EPOCHS"]
        )
        value_loss, actor_loss, entropy = jax.tree.map(jnp.mean, losses)
        metric = {
            "value_loss": value_loss,
            "actor_loss": actor_loss,
            "entropy": entropy,
            "games": dones.sum(),
            "games_cut_off": cut_off.sum(),
        }
        return (train_state, env_state, last_obs, rng), metric

    return _update_step


def make_eval(config, env, network):
    """Win rate of the player in one seat, with `opponent` in all the others.

    Who starts is random in every game, so the seat does not matter.
    """

    def play(params, opponent, rng):
        def step(carry):
            state, rng = carry
            rng, rng_me, rng_other, rng_step = jax.random.split(rng, 4)
            pi, _ = network.apply(
                params, env.observe(state, 0), env.legal_actions(state)
            )
            action = jnp.where(
                state.acting_player == 0,
                pi.sample(seed=rng_me),
                opponent(env, rng_other, state),
            )
            return env.play(rng_step, state, action)[0], rng

        rng, rng_reset = jax.random.split(rng)
        _, state = env.reset(rng_reset)
        state, _ = jax.lax.while_loop(lambda c: ~c[0].done, step, (state, rng))
        return state.winner == 0, state.step, env.public_vp(state)[0]

    @jax.jit
    def evaluate(params, rng):
        out = {}
        rngs = jax.random.split(rng, config["EVAL_GAMES"])
        for name, opponent in {"random": random_player, "rules": rule_player}.items():
            won, steps, points = jax.vmap(partial(play, params, opponent))(rngs)
            out[f"win_rate_vs_{name}"] = won.mean()
            out[f"game_length_vs_{name}"] = steps.mean()
            out[f"public_points_vs_{name}"] = points.mean()
        return out

    return evaluate


def train(config):
    """Train, or continue the run in SAVE_DIR. Returns the parameters."""
    env = make_env(config)
    network = ActorCritic(env.action_space(env.agents[0]).n, config["HIDDEN_SIZE"])
    per_update = config["NUM_ENVS"] * config["NUM_STEPS"]
    num_updates = int(config["TOTAL_TIMESTEPS"] // per_update)
    if num_updates < 1:
        raise ValueError("TOTAL_TIMESTEPS is less than one update")
    if per_update * env.num_agents % config["NUM_MINIBATCHES"]:
        raise ValueError("The samples do not split evenly into NUM_MINIBATCHES")

    learning_rate = config["LR"]
    if config["ANNEAL_LR"]:
        grad_steps = num_updates * config["UPDATE_EPOCHS"] * config["NUM_MINIBATCHES"]
        learning_rate = optax.linear_schedule(config["LR"], 0.0, grad_steps)

    rng, rng_init, rng_env, rng_eval = jax.random.split(
        jax.random.PRNGKey(config["SEED"]), 4
    )
    train_state = TrainState.create(
        apply_fn=network.apply,
        params=network.init(
            rng_init, jnp.zeros(env.obs_size), jnp.ones(env.num_actions, bool)
        ),
        tx=optax.chain(
            optax.clip_by_global_norm(config["MAX_GRAD_NORM"]),
            optax.adam(learning_rate, eps=1e-5),
        ),
    )

    # Settings that may differ when a run is continued
    free = ("EVAL_EVERY", "EVAL_GAMES", "SAVE_DIR", "WANDB_MODE", "ENTITY", "PROJECT")
    settings = {k: v for k, v in config.items() if k not in free}
    os.makedirs(config["SAVE_DIR"], exist_ok=True)
    path = partial(os.path.join, config["SAVE_DIR"])
    done = 0
    if os.path.exists(path("checkpoint.msgpack")):
        with open(path("config.json")) as f:
            if json.load(f) != settings:
                raise ValueError(
                    f"{config['SAVE_DIR']} holds a run with other settings; "
                    "choose another SAVE_DIR"
                )
        with open(path("checkpoint.msgpack"), "rb") as f:
            done, train_state, rng = serialization.from_bytes(
                (done, train_state, rng), f.read()
            )
        print(f"continuing after {done} of {num_updates} updates")
    else:
        with open(path("config.json"), "w") as f:
            json.dump(settings, f, indent=2)

    evaluate = make_eval(config, env, network)
    update_step = make_update(config, env, network)

    @partial(jax.jit, static_argnums=1)
    def run_updates(runner_state, n):
        return jax.lax.scan(update_step, runner_state, None, n)

    # Unfinished games are not saved, a continued run starts new ones.
    rng_env = jax.random.fold_in(rng_env, done)
    obs, env_state = jax.vmap(env.reset)(jax.random.split(rng_env, config["NUM_ENVS"]))
    runner_state = (train_state, env_state, obs, rng)

    def report(row):
        row = {k: round(float(v), 5) for k, v in row.items()}
        print(row, flush=True)
        with open(path("log.jsonl"), "a") as f:
            f.write(json.dumps(row) + "\n")
        wandb.log(row)

    if done == 0:
        report({"env_step": 0, **evaluate(train_state.params, rng_eval)})
    while done < num_updates:
        n = min(config["EVAL_EVERY"], num_updates - done)
        start = time.time()
        runner_state, metric = jax.block_until_ready(run_updates(runner_state, n))
        seconds = time.time() - start
        done += n
        params = runner_state[0].params
        report(
            {
                "env_step": done * per_update,
                "steps_per_second": n * per_update / seconds,
                **{k: v.sum() if "games" in k else v[-1] for k, v in metric.items()},
                **evaluate(params, jax.random.fold_in(rng_eval, done)),
            }
        )
        # Write next to the old save first, so that a crash cannot destroy it.
        with open(path("checkpoint.tmp"), "wb") as f:
            state = (done, runner_state[0], runner_state[3])
            f.write(serialization.to_bytes(state))
        os.replace(path("checkpoint.tmp"), path("checkpoint.msgpack"))
    return runner_state[0].params


@hydra.main(version_base=None, config_path="config", config_name="ippo_ff_catan")
def main(config):
    config = OmegaConf.to_container(config)
    wandb.init(
        entity=config["ENTITY"],
        project=config["PROJECT"],
        config=config,
        mode=config["WANDB_MODE"],
    )
    train(config)


if __name__ == "__main__":
    main()
