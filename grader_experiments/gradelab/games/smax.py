"""JaxMARL's SMAX (StarCraft-like battles) behind the `Game` interface.

Two armies of equal size fight, and each army is ONE player, who orders its units one
after the other. The interface lets one player act per step, so one battle step is
2 x units game steps: all orders of seat 0, then all of seat 1, then the units move and
shoot as in JaxMARL. Nobody sees an order of the other army before it is carried out.

Different from JaxMARL's usual SMAX on purpose: both players see the whole field. With
limited sight, hidden units would be one more difference between this game and
Overcooked. What is left to chance is small: where the units start, and how long a
weapon takes to reload.
"""

import jax
import jax.numpy as jnp
from flax import struct

from jaxmarl.environments.smax.smax_env import SMAX, Scenario

MOVES = 5  # four directions and "stop"; the orders after them are "attack unit j"
STOP = 4


@struct.dataclass
class SmaxState:
    env: struct.PyTreeNode
    orders: jax.Array  # (2 * units,), given so far in this battle step
    count: jax.Array  # how many of them are given
    damage: jax.Array  # by seat 0 minus by seat 1 in the last step, 1 = a whole army


class SmaxGameAdapter:
    """Graders predict who wins: 1 for a win, 0.5 for a draw, 0 for a loss."""

    def __init__(self, units=3, max_steps=50):
        marines = Scenario(jnp.zeros(2 * units, jnp.uint8), units, units, False, False)
        self.env = env = SMAX(scenario=marines, max_steps=max_steps)
        self.units = n = units
        self.num_players = 2
        self.num_actions = MOVES + n
        self.outcome_scale = 1.0
        self.max_steps = 2 * n * max_steps
        self.size = jnp.array([env.map_width, env.map_height], jnp.float32)
        self.full_health = env.unit_type_health[0]
        self.reload = env.unit_type_weapon_cooldowns[0]
        self.range = env.unit_type_attack_ranges[0]
        # Each player lists its own units first and numbers them so that "attack j"
        # means the j-th enemy of its list, for both seats
        self.listed = jnp.stack([jnp.arange(2 * n), jnp.arange(2 * n)[::-1]])
        # Seat 1 sees the field turned by half a circle, so that one network can play
        # both seats. Its orders to move are turned back.
        vec = env._decode_discrete_actions(jnp.arange(MOVES))[0]
        turned = jnp.abs(vec[:, None] + vec[None]).sum(-1).argmin(1)
        self.turned = jnp.concatenate([turned, jnp.arange(MOVES, self.num_actions)])
        start = env.reset(jax.random.PRNGKey(0))[1]
        gs = SmaxState(start, jnp.full(2 * n, STOP), jnp.array(0), jnp.zeros(()))
        self.obs_dim = len(self.observe(gs, 0))
        self.full_dim = len(self.observe_full(gs, 0))

    def reset(self, key):
        env = self.env.reset(key)[1]
        n = 2 * self.units
        return SmaxState(env, jnp.full(n, STOP), jnp.array(0), jnp.zeros(()))

    def _unit(self, gs):
        """The unit that gets the next order, in JaxMARL's numbering."""
        who = self.current_player(gs)
        return self.listed[who, gs.count - who * self.units]

    def step(self, key, gs, action):
        n = self.units
        who = self.current_player(gs)
        action = jnp.where(who == 1, self.turned[action], action)
        orders = gs.orders.at[self._unit(gs)].set(action.astype(gs.orders.dtype))
        waiting = gs.replace(orders=orders, count=gs.count + 1, damage=jnp.zeros(()))

        moves = {a: orders[i] for i, a in enumerate(self.env.agents)}
        env = self.env.step_env(key, gs.env, moves)[1]
        env = jax.tree.map(lambda a, b: a.astype(b.dtype), env, gs.env)
        lost = (gs.env.unit_health - env.unit_health) / (n * self.full_health)
        fought = SmaxState(
            env,
            jnp.full_like(gs.orders, STOP),
            jnp.zeros_like(gs.count),
            lost[n:].sum() - lost[:n].sum(),
        )
        last, done = gs.count == 2 * n - 1, self.is_done(gs)
        after = jax.tree.map(lambda a, b: jnp.where(last, a, b), fought, waiting)
        after = jax.tree.map(lambda a, b: jnp.where(done, a, b), gs, after)
        return after, self.outcome(after) * (self.is_done(after) & ~done)

    def current_player(self, gs):
        return (gs.count >= self.units).astype(int)

    def legal_actions(self, gs):
        """A living unit may move anywhere and shoot at living enemies in range."""
        unit, who = self._unit(gs), self.current_player(gs)
        enemies = self.listed[who, self.units :]
        place = gs.env.unit_positions
        near = jnp.linalg.norm(place[enemies] - place[unit], axis=-1) < self.range
        legal = jnp.concatenate(
            [jnp.ones(MOVES, bool), near & gs.env.unit_alive[enemies]]
        )
        return jnp.where(gs.env.unit_alive[unit], legal, jnp.arange(len(legal)) == STOP)

    def is_done(self, gs):
        return gs.env.done

    def score(self, gs):
        """Share of all health that is left, a naive guess at the chance to win."""
        health = gs.env.unit_health.reshape(2, -1).sum(1)
        return jnp.where(health.sum() > 0, health / jnp.maximum(health.sum(), 1), 0.5)

    def outcome(self, gs):
        """As in JaxMARL, only wiping out the enemy wins; time running out is a draw."""
        alive = gs.env.unit_alive.reshape(2, -1).any(1).astype(jnp.float32)
        return 0.5 + 0.5 * (alive - alive[::-1])

    def shaping(self, gs):
        """float[2], damage dealt minus damage taken. Only for training players."""
        return jnp.stack([gs.damage, -gs.damage])

    # --- seeing ---

    def observe(self, gs, player):
        """The whole field, own units first, with everybody's last carried out order.

        The player to act also sees which unit it orders, that unit's distance to all
        others, what it may do, and the orders it has already given in this step.
        """
        n, env = self.units, gs.env
        ids, turn = self.listed[player], 1.0 - 2.0 * player
        alive = env.unit_alive[ids][:, None].astype(jnp.float32)
        place = ((env.unit_positions / self.size) * 2 - 1)[ids] * turn
        shot = jax.nn.one_hot(env.prev_attack_actions[ids] - MOVES, n)
        units = jnp.concatenate(
            [
                alive,
                env.unit_health[ids][:, None] / self.full_health,
                place,
                env.unit_weapon_cooldowns[ids][:, None] / self.reload,
                env.prev_movement_actions[ids] * turn,
                shot,
            ],
            -1,
        )
        mine = self.current_player(gs) == player
        unit = self._unit(gs)
        away = (env.unit_positions[ids] - env.unit_positions[unit]) * turn / self.range
        away = away * alive * mine
        orders = jnp.where(player == 1, self.turned[gs.orders], gs.orders)[ids[:n]]
        given = jnp.arange(n) < gs.count - player * n
        orders = jax.nn.one_hot(orders, self.num_actions) * given[:, None]
        parts = [
            (units * alive).ravel(),
            jnp.concatenate(
                [away, jnp.linalg.norm(away, axis=-1)[:, None]], -1
            ).ravel(),
            (ids[:n] == unit) * mine,
            self.legal_actions(gs) * mine,
            orders.ravel(),
            jnp.array([1.0 - env.step / self.env.max_steps]),
        ]
        return jnp.concatenate([x.astype(jnp.float32) for x in parts])

    def observe_full(self, gs, player):
        """Adds the one thing that can be hidden, orders the other army already has."""
        n = self.units
        given = (jnp.arange(n) < gs.count) & (player == 1)
        orders = jax.nn.one_hot(gs.orders[:n], self.num_actions) * given[:, None]
        return jnp.concatenate([self.observe(gs, player), orders.ravel()])

    # --- redrawing ---

    def resample_hidden(self, key, gs, player):
        """Seat 1 cannot know seat 0's orders; every legal order counts equally."""
        n = self.units

        def draw(k, i):
            legal = self.legal_actions(gs.replace(count=i))
            return jax.random.categorical(k, jnp.where(legal, 0.0, -jnp.inf))

        drawn = jax.vmap(draw)(jax.random.split(key, n), jnp.arange(n))
        hidden = (player == 1) & (jnp.arange(n) < gs.count)
        orders = gs.orders.at[:n].set(jnp.where(hidden, drawn, gs.orders[:n]))
        return gs.replace(orders=orders), jnp.array(True)

    def resample_chance(self, key, gs):
        """Nothing to redraw: reloading times are drawn when a shot is fired."""
        del key
        return gs
