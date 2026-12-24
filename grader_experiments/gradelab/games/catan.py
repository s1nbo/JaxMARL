"""The Catan environment behind the `Game` interface."""

import jax
import jax.numpy as jnp

from jaxmarl.environments.catan import Catan


class CatanGameAdapter:
    """Graders predict whether the player wins: 1 for a win, 0 otherwise."""

    def __init__(self, **env_kwargs):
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
        return self.env.observe(gs, player).astype(jnp.float32)

    def observe_full(self, gs, player):
        return self.env.observe_full(gs, player).astype(jnp.float32)

    def resample_hidden(self, key, gs, player):
        return self.env.resample_hidden(key, gs, player)

    def resample_chance(self, key, gs):
        """Nothing to redraw: dice, steals and card draws come from step's key."""
        del key
        return gs
