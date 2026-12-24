from collections import Counter

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from gradelab.check_game import check_game
from gradelab.games.hanabi import HanabiGameAdapter, enumerate_hands
from gradelab.rollout import play_recorded, random_policy

TINY = dict(num_colors=2, num_ranks=2, hand_size=2, num_cards_of_rank=[2, 1])


def play(game, seed, n):
    keys = jax.random.split(jax.random.PRNGKey(seed), n)
    return jax.jit(jax.vmap(lambda k: play_recorded(game, random_policy(game), k)))(
        keys
    )


@pytest.mark.parametrize("kwargs", [{}, TINY, dict(num_agents=3), dict(num_agents=4)])
def test_game_checks(kwargs):
    out = check_game(HanabiGameAdapter(**kwargs))
    assert out["hidden_cards_moved"]


def test_plays_exactly_like_jaxmarl():
    game = HanabiGameAdapter()
    states, actions, lengths, _ = play(game, 1, 4)
    env = game.env
    for g in range(4):
        key = jax.random.split(jax.random.split(jax.random.PRNGKey(1), 4)[g])[0]
        obs, s = env.reset(key)
        for t in range(int(lengths[g])):
            gs = jax.tree.map(lambda x: x[g, t], states)
            for p, a in enumerate(env.agents):
                np.testing.assert_array_equal(
                    np.nan_to_num(np.asarray(obs[a], np.float32)), game.observe(gs, p)
                )
            act = {a: actions[g, t] for a in env.agents}
            obs, s, _, dones, _ = env.step_env(key, s, act)
        assert bool(dones["__all__"])


def test_reshuffle_keeps_every_card():
    game = HanabiGameAdapter()
    states, _, lengths, _ = play(game, 2, 32)
    for frac in (0.3, 0.7, 0.999):
        t = (lengths * frac).astype(int)
        pos = jax.tree.map(lambda x: x[jnp.arange(32), t], states)
        keys = jax.random.split(jax.random.PRNGKey(0), 32)
        me = jnp.arange(32) % 2
        fresh, ok = jax.vmap(game.resample_hidden)(keys, pos, me)
        assert ok.all()
        s = fresh.env
        total = (
            s.deck.sum(1)
            + s.discard_pile.sum(1)
            + s.fireworks
            + s.player_hands.sum((1, 2))
        ).reshape(32, -1)
        np.testing.assert_array_equal(total, np.tile(game.type_counts, (32, 1)))
        np.testing.assert_array_equal(s.deck.any((2, 3)), pos.env.deck.any((2, 3)))


def test_reshuffle_has_the_exact_probabilities():
    game = HanabiGameAdapter(
        num_colors=2, num_ranks=3, hand_size=2, num_cards_of_rank=[3, 2, 1]
    )
    states, _, lengths, _ = play(game, 3, 60)
    checked, n = 0, 20_000
    draw = jax.jit(
        lambda k, gs: jax.vmap(lambda k: game.resample_hidden(k, gs, 0))(
            jax.random.split(k, n)
        )
    )
    for g in range(60):
        t = int(lengths[g]) // 2
        gs = jax.tree.map(lambda x: x[g, t], states)
        held = np.asarray(gs.env.player_hands[0].any((1, 2)))
        masks = np.asarray(gs.env.card_knowledge[0] > 0)
        if not held.all() or masks.all():
            continue  # want positions with hints
        want = enumerate_hands(masks, game._unseen_counts(gs.env, 0))
        if len(want) < 3:
            continue
        if checked == 10:
            break
        fresh, ok = draw(jax.random.PRNGKey(g), gs)
        assert ok.all()
        hands = np.asarray(fresh.env.player_hands[:, 0].reshape(n, 2, -1).argmax(-1))
        got = Counter(map(tuple, hands.tolist()))
        assert set(got) <= set(want)
        for h, p in want.items():
            assert abs(got[h] / n - p) < 5 * np.sqrt(p * (1 - p) / n) + 1e-9
        checked += 1
    assert checked >= 5


def test_rewrite_past_with_the_real_hand_changes_nothing():
    game = HanabiGameAdapter()
    states, actions, lengths, _ = play(game, 4, 16)
    for g in range(16):
        past = jax.tree.map(lambda x: x[g], states)
        t = int(lengths[g] * 0.8)
        now = jax.tree.map(lambda x: x[t], past)
        for p in (0, 1):
            out = game.rewrite_past(past, actions[g], t, now, p)
            np.testing.assert_array_equal(out.env.player_hands, past.env.player_hands)


def test_rewrite_past_leaves_own_view_alone():
    """With other cards in hand, all the player saw earlier must still hold."""
    game = HanabiGameAdapter()
    states, actions, lengths, _ = play(game, 5, 16)
    changed = 0
    for g in range(16):
        past = jax.tree.map(lambda x: x[g], states)
        t = int(lengths[g] * 0.8)
        now = jax.tree.map(lambda x: x[t], past)
        world, ok = game.resample_hidden(jax.random.PRNGKey(g), now, 0)
        out = game.rewrite_past(past, actions[g], t, world, 0)
        see = jax.vmap(game.observe, in_axes=(0, None))
        np.testing.assert_array_equal(see(out, 0)[:t], see(past, 0)[:t])
        changed += int(
            (np.asarray(see(out, 1)[:t]) != np.asarray(see(past, 1)[:t])).any()
        )
    assert changed > 8
