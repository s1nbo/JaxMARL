"""Makes the outcome of a game more random and changes nothing else.

At the end of the game every point pays `prize` points with chance 1/prize and nothing
otherwise. On average a point is still worth one point, so every position has the same
true value as before. Rules, views and the current score stay the same too: the player
never learns about the lottery, and players of the plain game can be used as they are.
Only the outcomes that graders learn from become noisier.
"""

import jax
import jax.numpy as jnp
from flax import struct


@struct.dataclass
class LotteryState:
    plain: struct.PyTreeNode
    paid: jax.Array  # float[num_players], the outcome; 0 until the game is over


class Lottery:
    """For games whose outcome is a small whole number that all players share.

    `outcome_scale` stays that of the plain game, since it is part of the view and of
    the graders' training. A lucky game can therefore exceed it.
    """

    def __init__(self, game, prize):
        self.game, self.prize = game, prize
        for name in ("num_players", "num_actions", "obs_dim", "full_dim"):
            setattr(self, name, getattr(game, name))
        self.max_steps, self.outcome_scale = game.max_steps, game.outcome_scale

    def reset(self, key):
        return LotteryState(self.game.reset(key), jnp.zeros(self.num_players))

    def step(self, key, gs, action):
        plain, reward = self.game.step(key, gs.plain, action)
        ends = self.game.is_done(plain) & ~self.game.is_done(gs.plain)
        # a key of its own, so that the game goes on exactly as without the lottery
        luck = jax.random.uniform(jax.random.fold_in(key, 1), (self.tickets,))
        points = self.game.outcome(plain)
        won = (luck < 1 / self.prize) & (jnp.arange(self.tickets) < points[0])
        paid = jnp.where(ends, self.prize * won.sum().astype(jnp.float32), gs.paid)
        return LotteryState(plain, paid), reward

    @property
    def tickets(self):
        return int(self.outcome_scale)

    def outcome(self, gs):
        return gs.paid

    def expected_outcome(self, gs):
        """What a finished game pays on average. The true value uses this, so that it
        is measured as precisely as in the plain game."""
        return self.game.outcome(gs.plain)

    def current_player(self, gs):
        return self.game.current_player(gs.plain)

    def legal_actions(self, gs):
        return self.game.legal_actions(gs.plain)

    def is_done(self, gs):
        return self.game.is_done(gs.plain)

    def score(self, gs):
        return self.game.score(gs.plain)

    def shaping(self, gs):
        return self.game.shaping(gs.plain)

    def observe(self, gs, player):
        return self.game.observe(gs.plain, player)

    def observe_full(self, gs, player):
        return self.game.observe_full(gs.plain, player)

    def resample_hidden(self, key, gs, player):
        plain, ok = self.game.resample_hidden(key, gs.plain, player)
        return gs.replace(plain=plain), ok

    def resample_chance(self, key, gs):
        return gs.replace(plain=self.game.resample_chance(key, gs.plain))
