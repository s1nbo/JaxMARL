"""Stateless CartPole, a single-agent memory task from POPGym (Morad et al., 2023).

CartPole in which the agent sees positions but not velocities, optionally with noise.
"""

from functools import partial
from typing import Tuple

import jax
import jax.numpy as jnp
from flax import struct
from jaxtyping import Array, Float, Int, PRNGKeyArray

from jaxmarl.environments.multi_agent_env import (
    Actions,
    Dones,
    Infos,
    MultiAgentEnv,
    Observations,
    Rewards,
)
from jaxmarl.environments.multi_agent_env import State as BaseState
from jaxmarl.environments.spaces import Box, Discrete

# Constants of Gym's CartPole-v1.
GRAVITY = 9.8
POLE_MASS = 0.1
TOTAL_MASS = 1.0 + POLE_MASS
HALF_LENGTH = 0.5
FORCE = 10.0
DT = 0.02
MAX_ANGLE = 12 * 2 * jnp.pi / 360
MAX_X = 2.4
NUM_ACTIONS = 2


@struct.dataclass
class State(BaseState):
    physics: Float[Array, " 4"]  # x, x velocity, angle, angular velocity
    noise: Float[Array, " 2"]  # added to x and angle in the current observation
    last_action: Int[Array, ""]


class StatelessCartPole(MultiAgentEnv):
    """CartPole without velocities, as used in Lu et al. (arXiv:2303.03982).

    The observation is the noisy position and angle, the previous action (one-hot) and
    a flag for the first step, as in the POPGym baselines. A perfect episode returns 1.
    """

    def __init__(self, max_steps: int = 200, noise_sigma: float = 0.0):
        super().__init__(num_agents=1)
        self.max_steps = max_steps
        self.noise_sigma = noise_sigma
        self.agent = self.agents[0]
        # As in Gym, observations may go to twice the distance that ends an episode.
        self.obs_limit = jnp.array([2 * MAX_X, 2 * MAX_ANGLE])
        high = jnp.concatenate((self.obs_limit, jnp.ones(NUM_ACTIONS + 1)))
        low = jnp.concatenate((-self.obs_limit, jnp.zeros(NUM_ACTIONS + 1)))
        self.action_spaces = {self.agent: Discrete(NUM_ACTIONS)}
        self.observation_spaces = {self.agent: Box(low, high, (NUM_ACTIONS + 3,))}

    def _sample_noise(self, key: PRNGKeyArray) -> Float[Array, " 2"]:
        return self.noise_sigma * jax.random.normal(key, (2,))

    @partial(jax.jit, static_argnums=(0,))
    def reset(self, key: PRNGKeyArray) -> Tuple[Observations, State]:
        key_physics, key_noise = jax.random.split(key)
        state = State(
            done=jnp.array(False),
            step=jnp.array(0),
            physics=jax.random.uniform(key_physics, (4,), minval=-0.05, maxval=0.05),
            noise=self._sample_noise(key_noise),
            last_action=jnp.array(-1),  # one_hot(-1) is all zeros
        )
        return self.get_obs(state), state

    @partial(jax.jit, static_argnums=(0,))
    def step_env(
        self, key: PRNGKeyArray, state: State, actions: Actions
    ) -> Tuple[Observations, State, Rewards, Dones, Infos]:
        action = jnp.asarray(actions[self.agent]).squeeze()
        x, x_dot, angle, angle_dot = state.physics
        sin, cos = jnp.sin(angle), jnp.cos(angle)
        force = jnp.where(action == 1, FORCE, -FORCE)

        # Same equations and Euler step as Gym's CartPole.
        pole_moment = POLE_MASS * HALF_LENGTH
        temp = (force + pole_moment * angle_dot**2 * sin) / TOTAL_MASS
        angle_acc = (GRAVITY * sin - cos * temp) / (
            HALF_LENGTH * (4 / 3 - POLE_MASS * cos**2 / TOTAL_MASS)
        )
        x_acc = temp - pole_moment * angle_acc * cos / TOTAL_MASS
        velocities = jnp.array([x_dot, x_acc, angle_dot, angle_acc])
        physics = state.physics + DT * velocities

        step = state.step + 1
        fallen = (jnp.abs(physics[0]) > MAX_X) | (jnp.abs(physics[2]) > MAX_ANGLE)
        done = fallen | (step >= self.max_steps)
        state = state.replace(
            done=done,
            step=step,
            physics=physics,
            noise=self._sample_noise(key),
            last_action=action.astype(state.last_action.dtype),
        )
        reward = jnp.array(1 / self.max_steps)
        dones = {self.agent: done, "__all__": done}
        return self.get_obs(state), state, {self.agent: reward}, dones, {}

    @partial(jax.jit, static_argnums=(0,))
    def get_obs(self, state: State) -> Observations:
        seen = state.physics[jnp.array([0, 2])] + state.noise
        obs = jnp.concatenate(
            (
                jnp.clip(seen, -self.obs_limit, self.obs_limit),
                jax.nn.one_hot(state.last_action, NUM_ACTIONS),
                (state.step == 0)[None].astype(jnp.float32),
            )
        )
        return {self.agent: obs}

    @partial(jax.jit, static_argnums=(0,))
    def get_avail_actions(self, state: State):
        return {self.agent: jnp.ones(NUM_ACTIONS, dtype=bool)}

    @property
    def agent_classes(self) -> dict:
        return {"agent": self.agents}
