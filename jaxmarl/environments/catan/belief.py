"""What a player can and cannot know about the hidden cards.

Resource cards. Everything that moves resource cards is public except the kind
of a stolen card, which only the thief and the victim see. With 2 players both
always see it, so each can work out the other's hand exactly and there is
nothing to redraw. With 3 or 4 players each seat keeps a set of samples
("particles") of all hands. Every action moves the public cards in all samples,
guesses the card in a robbery the seat did not see, and drops the samples that
the new information rules out. This is a particle filter: approximate, but
never based on the true hands unless every sample dies, which is flagged in
`State.belief_failed`.

Development cards. A player knows their own cards, all played cards and how many
each opponent holds. The opponents' cards and the deck together are one unknown
pile, and every deal of it is equally likely, except deals in which an opponent
would already have won. We do not use what opponents chose to do (say, not
playing a knight) as evidence, nor that a player who has since lost a bonus
would have won earlier with a certain card.
"""

import jax
import jax.numpy as jnp

VICTORY_POINT = 4
MAX_TRIES = 1000


def update_belief(key, s, monopoly):
    """Update all samples after an action.

    `s` already holds the new hands. `monopoly` is the resource taken by a
    monopoly card, or -1.
    """
    P, K = s.belief.shape[:2]
    thief, victim, card = s.last_actor, s.last_victim, s.last_stolen
    robbed = victim >= 0
    victim = jnp.maximum(victim, 0)

    def one_seat(key, seat, hands):
        k_card, k_pick, k_index = jax.random.split(key, 3)
        saw = (seat == thief) | (seat == victim)
        held = hands[:, victim]  # [K, 5]
        guess = jax.random.categorical(k_card, jnp.log(jnp.maximum(held, 0)), axis=1)
        taken = jnp.where(saw, card, guess)
        share = jnp.take_along_axis(held, jnp.full((K, 1), jnp.maximum(card, 0)), 1)
        likely = share[:, 0] / jnp.maximum(held.sum(1), 1)
        weight = jnp.where(robbed & saw, likely, 1.0)

        move = jax.nn.one_hot(taken, 5, dtype=jnp.int32) * robbed
        hands = hands + s.last_gain
        hands = hands.at[:, thief].add(move).at[:, victim].add(-move)
        weight = weight * (hands >= 0).all((1, 2))
        # After a monopoly nobody else holds that resource.
        rest = hands[:, :, jnp.maximum(monopoly, 0)].sum(1)
        mine = hands[:, thief, jnp.maximum(monopoly, 0)]
        weight = weight * ((monopoly < 0) | (rest == mine))

        failed = weight.sum() <= 0
        pick = jax.random.categorical(k_pick, jnp.log(weight), shape=(K,))
        pick = jnp.where((weight == 1).all(), jnp.arange(K), pick)
        hands = jnp.where(failed, s.hands, hands[pick])
        return hands, failed

    belief, failed = jax.vmap(one_seat)(
        jax.random.split(key, P), jnp.arange(P), s.belief
    )
    return s.replace(belief=belief, belief_failed=s.belief_failed | failed)


def _deal_dev_cards(key, state, player):
    """Deal the unknown pile to the opponents' slots at random."""
    P = state.dev_hand.shape[0]
    others = jnp.arange(P) != player
    pile = state.dev_deck + (state.dev_hand * others[:, None]).sum(0)
    # The pile as a shuffled list; real cards first, padding (-1) after them.
    cards = jnp.repeat(jnp.arange(5), pile, total_repeat_length=25)
    cards = jnp.where(jnp.arange(25) < pile.sum(), cards, -1)
    order = jax.random.uniform(key, (25,)) + (cards < 0)
    cards = cards[jnp.argsort(order)]

    # Slots in seat order, and for each seat old cards before new ones.
    new = state.dev_new.sum(1) * others
    old = state.dev_hand.sum(1) * others - new
    ends = jnp.cumsum(jnp.stack([old, new], 1).ravel())
    slot = jnp.searchsorted(ends, jnp.arange(25), side="right")
    dealt = jax.nn.one_hot(slot, 2 * P, dtype=jnp.int32).T @ jax.nn.one_hot(
        cards, 5, dtype=jnp.int32
    )
    dealt = dealt.reshape(P, 2, 5)
    hand = jnp.where(others[:, None], dealt.sum(1), state.dev_hand)
    fresh = jnp.where(others[:, None], dealt[:, 1], state.dev_new)
    return hand, fresh, pile - (dealt.sum((0, 1)))


def resample_hidden(env, key, state, player):
    """Return (state, ok) with everything `player` cannot know redrawn.

    `observe(state, player)` stays the same. `ok` is False if no deal was found
    in which no opponent has already won (the last deal is then used), or if the
    samples of this player died at some point, so that they may know too much.
    `belief_particles` makes the second case rarer. Call this
    on the original state each time: the result keeps tracking only what
    `player` knows, not what the other seats would know.
    """
    k_dev, k_hand = jax.random.split(key)
    others = jnp.arange(env.num_agents) != player
    public = env.public_vp(state)

    def valid(hand):
        # An opponent who already shows enough points can only win on their own
        # turn, so their cards tell us nothing.
        hidden = hand[:, VICTORY_POINT]
        below = (public + hidden < env.victory_points) | (public >= env.victory_points)
        return (below | ~others).all() | state.done

    def body(carry):
        key, tries, *_ = carry
        key, sub = jax.random.split(key)
        hand, fresh, deck = _deal_dev_cards(sub, state, player)
        return key, tries + 1, hand, fresh, deck, valid(hand)

    first = body((k_dev, 0))
    _, _, hand, fresh, deck, ok = jax.lax.while_loop(
        lambda c: ~c[5] & (c[1] < MAX_TRIES), body, first
    )
    new = state.replace(dev_hand=hand, dev_new=fresh, dev_deck=deck)

    if env.num_agents > 2:
        K = env.belief_particles
        if not K:
            raise ValueError("resample_hidden with 3+ players needs belief_particles")
        hands = state.belief[player][jax.random.randint(k_hand, (), 0, K)]
        saw = (state.last_actor == player) | (state.last_victim == player)
        # The other seats now live in the redrawn game; let them know its hands.
        belief = jnp.where(others[:, None, None, None], hands, state.belief)
        new = new.replace(
            hands=hands,
            last_stolen=jnp.where(saw, state.last_stolen, -1),
            belief=belief,
        )
        ok = ok & ~state.belief_failed[player]
    return new, ok
