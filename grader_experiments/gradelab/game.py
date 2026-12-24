"""The only thing the player, replays and graders know about a game.

A game is a plain object with the attributes and methods of `Game`. Everything
is for ONE game and must work under jit and vmap; callers add the batching.

Saving and restoring: a `GameState` is any JAX pytree of arrays that fully
describes the game, so keeping the pytree saves it and passing it back to
`step` restores it. It must not hold a random key: all randomness comes from
the `key` arguments, so the same position can be replayed with new luck.
"""

from typing import Any, Protocol, runtime_checkable

import jax

GameState = Any


@runtime_checkable
class Game(Protocol):
    num_players: int
    num_actions: int
    obs_dim: int  # length of observe()
    full_dim: int  # length of observe_full()
    max_steps: int  # no game may last longer than this
    outcome_scale: float  # largest possible outcome, used to normalise

    def reset(self, key: jax.Array) -> GameState:
        """Start a new game."""

    def step(self, key: jax.Array, gs: GameState, action: jax.Array):
        """Current player takes `action`. Returns (gs, reward[num_players]).

        Never auto-resets. Stepping a finished game returns it unchanged with
        zero reward. Chance during the step (dice, steals) uses `key`.
        """

    def current_player(self, gs: GameState) -> jax.Array:
        """Index of the player to act."""

    def legal_actions(self, gs: GameState) -> jax.Array:
        """bool[num_actions] for the current player."""

    def is_done(self, gs: GameState) -> jax.Array:
        """Whether the game is over."""

    def score(self, gs: GameState) -> jax.Array:
        """float[num_players], the public score now (Hanabi points, Catan VP)."""

    def outcome(self, gs: GameState) -> jax.Array:
        """float[num_players], what graders predict. Read only once done."""

    def observe(self, gs: GameState, player: jax.Array) -> jax.Array:
        """float[obs_dim], everything `player` sees now, seats relative to them.

        Must include the last public event (move made, dice rolled), because a
        history grader's input is exactly the sequence of these vectors.
        """

    def observe_full(self, gs: GameState, player: jax.Array) -> jax.Array:
        """float[full_dim], observe() followed by every player's hidden cards.

        Leaves out future chance: deck order and dice.
        """

    def resample_hidden(self, key: jax.Array, gs: GameState, player: jax.Array):
        """Redraw all that `player` cannot know: hidden cards and deck order.

        Uniform over the deals that fit everything the player has been shown.
        observe(gs, player) must come out identical. Returns (gs, ok); ok is
        False if no valid deal was found.
        """

    def resample_chance(self, key: jax.Array, gs: GameState) -> GameState:
        """Redraw only future chance (deck order). All hands stay as they are."""


@runtime_checkable
class HistoryGame(Game, Protocol):
    """Optional extra, for exact beliefs that also use the others' moves."""

    def rewrite_past(self, past: GameState, actions, length, world, player):
        """Put `world`'s hidden cards of `player` into the earlier states.

        `past` has a leading time axis; entries at or after `length` are
        ignored. Returns states in the same layout.
        """
