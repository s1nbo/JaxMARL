"""The Catan environment behind the `Game` interface."""

import jax
import jax.numpy as jnp

from jaxmarl.environments.catan import Catan


class CatanGameAdapter:
    """Graders predict whether the player wins: 1 for a win, 0 otherwise."""

    def __init__(self, shown_victory_points=None, **env_kwargs):
        """`shown_victory_points`: the goal that players read in their observation, if
        it isn't the real one. A player trained on games to 10 points has only ever
        seen a 10 there. Another number would change its moves in an arbitrary way, so
        it can be kept when the same player plays shorter or longer games.
        """
        # Whole games are stored step by step, so keep the cut-off tighter than
        # the environment's 3000. Rule-based games took at most 675 of 512 played.
        env = Catan(**{"max_steps": 1000, **env_kwargs})
        self.env = env
        self.num_players = env.num_agents
        self.num_actions = int(env.num_actions)
        self.obs_dim = int(env.obs_size)
        self.full_dim = int(env.full_obs_size)
        self.max_steps = int(env.max_steps)
        self.outcome_scale = 1.0
        self.shown_victory_points = shown_victory_points or env.victory_points
        # the goal is the last of the turn's features; graders read it here too
        self._goal = env.obs_slices["turn_info"].stop - 1

    def reset(self, key):
        return self.env.reset(key)[1]

    def step(self, key, gs, action):
        new, reward, _ = self.env.play(key, gs, action)
        return new, jnp.asarray(reward, jnp.float32)

    def current_player(self, gs):
        return self.env.current_player(gs)

    def legal_actions(self, gs):
        return self.env.legal_actions(gs).astype(bool)

    def is_done(self, gs):
        return gs.done

    def score(self, gs):
        """Share of all public points, a naive guess at the chance to win."""
        points = self.env.public_vp(gs).astype(jnp.float32)
        return points / jnp.maximum(points.sum(), 1.0)

    def outcome(self, gs):
        return jax.nn.one_hot(gs.winner, self.num_players)

    def observe(self, gs, player):
        return self._show_goal(self.env.observe(gs, player))

    def observe_full(self, gs, player):
        return self._show_goal(self.env.observe_full(gs, player))

    def _show_goal(self, obs):
        obs = obs.astype(jnp.float32)
        if self.shown_victory_points == self.env.victory_points:
            return obs
        return obs.at[self._goal].set(self.shown_victory_points / 10)

    def resample_hidden(self, key, gs, player):
        return self.env.resample_hidden(key, gs, player)

    def resample_chance(self, key, gs):
        """Nothing to redraw: dice, steals and card draws come from step's key."""
        del key
        return gs
