"""JaxMARL's Overcooked behind the `Game` interface.

In Overcooked both cooks move at the same time. The interface lets one player act
per step, so one kitchen step is two game steps: seat 0 chooses, then seat 1, then
both moves happen. Seat 1 is not shown what seat 0 chose, so nobody gains from the
order, and the kitchen behaves exactly as in JaxMARL.
"""

import warnings

import jax
import jax.numpy as jnp
from flax import struct

from jaxmarl.environments.overcooked.layouts import overcooked_layouts
from jaxmarl.environments.overcooked.overcooked import (
    DELIVERY_REWARD,
    POT_FULL_STATUS,
    Overcooked,
)


@struct.dataclass
class OvercookedState:
    env: struct.PyTreeNode
    soups: jax.Array  # delivered so far by both cooks together
    chosen: jax.Array  # seat 0's move while seat 1 still chooses, else num_actions
    shaped: jax.Array  # (2,), JaxMARL's extra training reward for the last step


class OvercookedGameAdapter:
    """Graders predict how many soups both cooks deliver in the whole game."""

    def __init__(self, layout="cramped_room", max_steps=400):
        with warnings.catch_warnings():
            # JaxMARL recommends OvercookedV2 for new work
            warnings.simplefilter("ignore", DeprecationWarning)
            env = Overcooked(layout=overcooked_layouts[layout], max_steps=max_steps)
        self.env = env
        self.num_players = 2
        self.num_actions = len(env.action_set)
        self.view_dim = env.height * env.width * env.obs_shape[2]
        # JaxMARL's view, the clock, the soups so far, the own move if already made
        self.obs_dim = self.view_dim + 2 + self.num_actions
        self.full_dim = self.obs_dim + self.num_actions
        self.max_steps = 2 * max_steps
        # A soup cooks for 20 steps and a pot holds one, so more is impossible
        pots = len(overcooked_layouts[layout]["pot_idx"])
        self.outcome_scale = float(pots * (max_steps // POT_FULL_STATUS))

    def reset(self, key):
        env = self.env.reset(key)[1]
        return OvercookedState(
            env, jnp.zeros(()), jnp.array(self.num_actions), jnp.zeros(2)
        )

    def step(self, key, gs, action):
        action = jnp.asarray(action, gs.chosen.dtype)
        waiting = gs.replace(chosen=action, shaped=jnp.zeros(2))
        # `take` in the environment clips "no move yet"; that branch is not used then
        moves = {"agent_0": gs.chosen, "agent_1": action}
        _, env, reward, _, info = self.env.step_env(key, gs.env, moves)
        env = jax.tree.map(lambda n, o: n.astype(o.dtype), env, gs.env)
        soups = reward["agent_0"] / DELIVERY_REWARD
        shaped = jnp.stack([info["shaped_reward"][a] for a in self.env.agents])
        both = OvercookedState(
            env,
            gs.soups + soups,
            jnp.full_like(gs.chosen, self.num_actions),
            shaped / DELIVERY_REWARD,
        )
        first, done = self.current_player(gs) == 0, self.is_done(gs)
        after = jax.tree.map(lambda a, b: jnp.where(first, a, b), waiting, both)
        after = jax.tree.map(lambda a, b: jnp.where(done, a, b), gs, after)
        return after, jnp.full(2, after.soups - gs.soups)

    def current_player(self, gs):
        return (gs.chosen < self.num_actions).astype(int)

    def legal_actions(self, gs):
        return jnp.ones(self.num_actions, bool)

    def is_done(self, gs):
        return gs.env.done

    def score(self, gs):
        return jnp.full(2, gs.soups)

    def outcome(self, gs):
        return self.score(gs)

    def shaping(self, gs):
        """float[2], extra reward for the step that led here, in soups.

        Only for training players, and faded out there. It is no part of `score`
        or `outcome`: graders and replays count delivered soups alone.
        """
        return gs.shaped

    # --- seeing ---

    def _chosen(self, gs):
        return jax.nn.one_hot(gs.chosen, self.num_actions)  # zeros if no move yet

    def observe(self, gs, player):
        """Both cooks see the whole kitchen. A cook does not see a move the other
        has chosen but not made; JaxMARL leaves out the clock and the soups so far."""
        view = self.env.get_obs(gs.env)
        view = jnp.stack([view[a].ravel() for a in self.env.agents])[player]
        extra = jnp.array(
            [1.0 - gs.env.step / self.env.max_steps, gs.soups / self.outcome_scale]
        )
        own = self._chosen(gs) * (player == 0)
        return jnp.concatenate([view.astype(jnp.float32), extra, own])

    def observe_full(self, gs, player):
        """Adds the one thing that can be hidden, a move the other cook has chosen."""
        other = self._chosen(gs) * (player == 1)
        return jnp.concatenate([self.observe(gs, player), other])

    # --- redrawing ---

    def resample_hidden(self, key, gs, player):
        """Seat 1 cannot know seat 0's choice; every move counts equally."""
        move = jax.random.randint(key, (), 0, self.num_actions, gs.chosen.dtype)
        hidden = (player == 1) & (self.current_player(gs) == 1)
        return gs.replace(chosen=jnp.where(hidden, move, gs.chosen)), jnp.array(True)

    def resample_chance(self, key, gs):
        """Nothing to redraw: after the start only the cooks' own moves are random."""
        del key
        return gs
