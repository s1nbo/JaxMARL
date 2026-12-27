"""Repeat Previous, a memory task from POPGym (Morad et al., ICLR 2023)."""

from functools import partial
from typing import Tuple

import jax
import jax.numpy as jnp
from flax import struct
from jaxtyping import Array, Int, PRNGKeyArray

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

NUM_SUITS = 4
DECK_SIZE = 52


@struct.dataclass
class State(BaseState):
    """State of the Repeat Previous environment.

    Attributes:
        suits: Suit of each card in the shuffled deck.
        last_action: Previous action, or -1 on the first step.
    """

    suits: Int[Array, " num_cards"]
    last_action: Int[Array, ""]


class RepeatPrevious(MultiAgentEnv):
    """Name the suit shown ``k`` steps ago, with a single agent.

    Follows the variant used in Lu et al. (arXiv:2303.03982), where the answer at step
    t is the card of step t - k. The original POPGym asks for step t - k + 1.

    The observation is the current suit, the previous action (both one-hot) and a flag
    for the first step, as in the POPGym baselines. A perfect episode returns 1.

    Args:
        num_decks: Number of 52-card decks shuffled together. An episode shows every
            card once.
        k: How many steps back the agent must remember.
    """

    def __init__(self, num_decks: int = 1, k: int = 4):
        super().__init__(num_agents=1)
        self.num_cards = DECK_SIZE * num_decks
        assert 0 < k < self.num_cards, "k must be between 1 and the number of cards"
        self.k = k
        self.agent = self.agents[0]
        self.action_spaces = {self.agent: Discrete(NUM_SUITS)}
        self.observation_spaces = {self.agent: Box(0.0, 1.0, (2 * NUM_SUITS + 1,))}

    @partial(jax.jit, static_argnums=(0,))
    def reset(self, key: PRNGKeyArray) -> Tuple[Observations, State]:
        suits = jax.random.permutation(key, jnp.arange(self.num_cards) % NUM_SUITS)
        state = State(
            done=jnp.array(False),
            step=jnp.array(0),
            suits=suits,
            last_action=jnp.array(-1),  # one_hot(-1) is all zeros
        )
        return self.get_obs(state), state

    @partial(jax.jit, static_argnums=(0,))
    def step_env(
        self, key: PRNGKeyArray, state: State, actions: Actions
    ) -> Tuple[Observations, State, Rewards, Dones, Infos]:
        action = jnp.asarray(actions[self.agent]).squeeze()
        correct = state.suits[state.step - self.k] == action
        reward = jnp.where(correct, 1.0, -1.0) / (self.num_cards - self.k)
        reward = jnp.where(state.step < self.k, 0.0, reward)

        step = state.step + 1
        done = step >= self.num_cards
        state = state.replace(
            done=done, step=step, last_action=action.astype(state.last_action.dtype)
        )
        dones = {self.agent: done, "__all__": done}
        return self.get_obs(state), state, {self.agent: reward}, dones, {}

    @partial(jax.jit, static_argnums=(0,))
    def get_obs(self, state: State) -> Observations:
        obs = jnp.concatenate(
            (
                jax.nn.one_hot(state.suits[state.step], NUM_SUITS),
                jax.nn.one_hot(state.last_action, NUM_SUITS),
                (state.step == 0)[None].astype(jnp.float32),
            )
        )
        return {self.agent: obs}

    @partial(jax.jit, static_argnums=(0,))
    def get_avail_actions(self, state: State):
        return {self.agent: jnp.ones(NUM_SUITS, dtype=bool)}

    @property
    def agent_classes(self) -> dict:
        return {"agent": self.agents}
