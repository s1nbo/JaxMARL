"""JaxMARL's Hanabi behind the `Game` interface."""

import itertools

import jax
import jax.numpy as jnp
import numpy as np
from flax import struct

from jaxmarl.environments.hanabi.hanabi import HanabiEnv


@struct.dataclass
class HanabiState:
    """JaxMARL describes the last move with (state before, move), so keep both."""

    env: struct.PyTreeNode
    prev: struct.PyTreeNode
    last_action: jax.Array


class HanabiGameAdapter:
    def __init__(self, max_resample_tries=100_000, **env_kwargs):
        env_kwargs = dict(env_kwargs)
        if "num_cards_of_rank" in env_kwargs:
            env_kwargs["num_cards_of_rank"] = np.array(env_kwargs["num_cards_of_rank"])
        env = HanabiEnv(**env_kwargs)
        if env.shuffle_player_order:
            raise ValueError("Seats must equal player indices")
        self.env = env
        self.num_players = env.num_agents
        self.num_actions = int(env.num_moves)
        self.obs_dim = int(env.obs_size)
        self.num_types = env.num_colors * env.num_ranks
        self.deck_size = int(env.deck_size)
        self.full_dim = self.obs_dim + env.hand_size * self.num_types
        self.outcome_scale = float(self.num_types)
        # Every non-hint uses up a card or a last-round turn. Every hint needs a
        # token: the starting ones, one per discard, one per finished colour.
        draws = self.deck_size - env.num_agents * env.hand_size + env.num_agents
        self.max_steps = int(2 * draws + env.max_info_tokens + env.num_colors + 1)
        self.max_resample_tries = max_resample_tries
        # card id = colour * num_ranks + rank, as in JaxMARL's card_knowledge
        self.type_counts = jnp.asarray(
            np.tile(env.num_cards_of_rank, env.num_colors), dtype=jnp.int32
        )

    # --- playing ---

    def reset(self, key):
        _, s = self.env.reset(key)
        return HanabiState(s, s, jnp.array(self.num_actions - 1))

    def step(self, key, gs, action):
        del key  # Hanabi has no chance after the shuffle
        new, reward = self.env.step_game(gs.env, self.current_player(gs), action)
        # step_game mixes int and float token arrays; keep the dtypes fixed
        new = jax.tree.map(lambda n, o: n.astype(o.dtype), new, gs.env)
        done = self.is_done(gs)
        after = HanabiState(new, gs.env, jnp.asarray(action, gs.last_action.dtype))
        after = jax.tree.map(lambda a, b: jnp.where(done, a, b), gs, after)
        reward = jnp.where(done, 0.0, jnp.asarray(reward, jnp.float32))
        return after, jnp.full((self.num_players,), reward)

    def current_player(self, gs):
        return jnp.argmax(gs.env.cur_player_idx)

    def legal_actions(self, gs):
        legal = self.env.get_legal_moves(gs.env)
        legal = jnp.stack([legal[a] for a in self.env.agents])
        return legal[self.current_player(gs)].astype(bool)

    def is_done(self, gs):
        return gs.env.terminal

    def score(self, gs):
        return jnp.full((self.num_players,), gs.env.score.astype(jnp.float32))

    def outcome(self, gs):
        return self.score(gs)

    # --- seeing ---

    def observe(self, gs, player):
        obs = self.env.get_obs(gs.env, gs.prev, gs.last_action)
        obs = jnp.stack([obs[a] for a in self.env.agents])[player]
        # JaxMARL divides 0 by 0 for cards ruled out by public counts
        return jnp.nan_to_num(obs.astype(jnp.float32))

    def observe_full(self, gs, player):
        """The view already shows the other hands, so add the player's own."""
        own = gs.env.player_hands[player].ravel().astype(jnp.float32)
        return jnp.concatenate([self.observe(gs, player), own])

    # --- reshuffling ---

    def _deck_from_counts(self, key, s, counts):
        """Put the cards in `counts` in random order into the undealt places."""
        n = self.deck_size
        cards = jnp.repeat(jnp.arange(self.num_types), counts, total_repeat_length=n)
        num = counts.sum()
        order = jnp.argsort(
            jnp.where(jnp.arange(n) < num, jax.random.uniform(key, (n,)), 2.0)
        )
        undealt = s.deck.any(axis=(1, 2))
        # k-th undealt place gets the k-th shuffled card
        slot = jnp.cumsum(undealt) - 1
        ids = cards[order][slot]
        deck = jax.nn.one_hot(ids, self.num_types) * undealt[:, None]
        return deck.reshape(s.deck.shape).astype(s.deck.dtype)

    def resample_chance(self, key, gs):
        counts = gs.env.deck.sum(axis=0).ravel().astype(jnp.int32)
        deck = self._deck_from_counts(key, gs.env, counts)
        return gs.replace(env=gs.env.replace(deck=deck))

    def _unseen_counts(self, s, player):
        others = s.player_hands.at[player].set(0).sum(axis=(0, 1))
        seen = s.discard_pile.sum(axis=0) + s.fireworks + others
        return self.type_counts - seen.ravel().astype(jnp.int32)

    def resample_hidden(self, key, gs, player):
        """Exact uniform draw over the deals that fit the hints.

        Cards are proposed slot by slot from the unseen cards the hints allow.
        Such a proposal is too likely by the product of the shares left at each
        slot, so it is accepted with probability equal to that product divided
        by its upper bound.
        """
        s = gs.env
        held = s.player_hands[player].any(axis=(1, 2))
        allowed = (s.card_knowledge[player] > 0) & held[:, None]
        unseen = self._unseen_counts(s, player)
        bound = jnp.where(held, (allowed * unseen).sum(axis=1), 1)

        def propose(key):
            def slot(counts, x):
                k, mask, is_held, b = x
                w = counts * mask
                card = jax.random.categorical(k, jnp.log(w.astype(jnp.float32)))
                counts = counts - is_held * jax.nn.one_hot(card, len(w), dtype=int)
                share = jnp.where(is_held, w.sum() / b, 1.0)
                return counts, (card, share)

            k_slots, k_accept = jax.random.split(key)
            keys = jax.random.split(k_slots, len(held))
            counts, (cards, shares) = jax.lax.scan(
                slot, unseen, (keys, allowed, held, bound)
            )
            ok = jax.random.uniform(k_accept) < shares.prod()
            return cards, counts, ok

        def body(carry):
            i, _, _, _ = carry
            return (i + 1, *propose(jax.random.fold_in(key, i)))

        def cond(carry):
            return ~carry[3] & (carry[0] < self.max_resample_tries)

        init = (0, jnp.zeros(len(held), int), unseen, jnp.array(False))
        _, cards, counts, ok = jax.lax.while_loop(cond, body, init)

        hand = jax.nn.one_hot(cards, self.num_types) * held[:, None]
        hand = hand.reshape(s.player_hands[player].shape)
        k_deck = jax.random.fold_in(key, self.max_resample_tries)
        deck = self._deck_from_counts(k_deck, s, jnp.maximum(counts, 0))
        new = s.replace(
            player_hands=s.player_hands.at[player].set(hand.astype(s.deck.dtype)),
            deck=deck,
        )
        new = jax.tree.map(lambda a, b: jnp.where(ok, a, b), new, s)
        return gs.replace(env=new), ok

    # --- beliefs that also use the other players' moves ---

    def rewrite_past(self, past, actions, length, world, player):
        """See `HistoryGame`. Follows each current card back to when it was drawn."""
        hand = world.env.player_hands[player]
        H = self.env.hand_size
        steps = jnp.arange(actions.shape[0])

        def back(slot_of_card, x):
            t, state_env, action = x
            mine = jnp.argmax(state_env.cur_player_idx) == player
            moved = (t < length) & mine & (action < 2 * H)
            gone = action % H
            # Before this move: slots from `gone` on were one further right, and
            # the card now in the last slot had not been drawn yet (-1).
            before = jnp.where(slot_of_card >= gone, slot_of_card + 1, slot_of_card)
            before = jnp.where(before >= H, -1, before)
            before = jnp.where(slot_of_card < 0, -1, before)
            slot = jnp.where(moved, before, slot_of_card)
            return slot, slot

        # slots[t] = where today's cards were in the hand at step t
        _, slots = jax.lax.scan(
            back, jnp.arange(H), (steps, past.env, actions), reverse=True
        )

        def put(old_hand, slot, use):
            def one(h, x):
                card, sl = x
                present = (sl >= 0) & use & h[jnp.maximum(sl, 0)].any()
                return jnp.where(present, h.at[sl].set(card), h), None

            return jax.lax.scan(one, old_hand, (hand, slot))[0]

        new_hands = jax.vmap(put)(
            past.env.player_hands[:, player], slots, steps < length
        )
        env = past.env.replace(
            player_hands=past.env.player_hands.at[:, player].set(new_hands)
        )
        # `prev` is only read for the acting player's played card, which is public
        return past.replace(env=env)


def enumerate_hands(masks, counts):
    """Exact probabilities of all hands, for tests on tiny decks."""
    out = {}
    for hand in itertools.product(*[np.flatnonzero(m) for m in masks]):
        left, ways = np.array(counts), 1
        for c in hand:
            ways *= max(left[c], 0)
            left[c] -= 1
        if ways:
            out[tuple(int(c) for c in hand)] = ways
    total = sum(out.values())
    return {h: w / total for h, w in out.items()}
