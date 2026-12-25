import re
from pathlib import Path

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from gradelab import evaluate, graders
from gradelab.games.hanabi import HanabiGameAdapter
from gradelab.models.memory import GRU, check_memory
from gradelab.rollout import play_recorded
from gradelab.truth import move_log_likelihood, truths

ROOT = Path(__file__).resolve().parents[1]
SMALL = dict(num_colors=2, num_ranks=3, hand_size=2, num_cards_of_rank=[3, 2, 1])


def test_graders_know_no_game():
    files = [ROOT / "gradelab/graders.py", *(ROOT / "gradelab/models").glob("*.py")]
    for f in files:
        for line in f.read_text().splitlines():
            if re.match(r"\s*(from|import) ", line):
                assert "games" not in line and "jaxmarl" not in line, (f, line)


def test_gru_is_a_valid_memory():
    check_memory(GRU)


class TwoCarries(nn.Module):
    """Stands in for a module such as S5: a list of complex carries."""

    @nn.compact
    def __call__(self, carry, x):
        ins, resets = x
        out = nn.Dense(ins.shape[-1])(ins)
        new = []
        for i, c in enumerate(carry):

            def step(h, a, i=i):
                u, r = a
                h = jnp.where(r[None, :, None], 0, h) * (0.5 + 0.3j * i) + u
                return h, h[0].real

            c, out = jax.lax.scan(step, c, (out, resets))
            new.append(c)
        return new, out

    @staticmethod
    def initialize_carry(batch, features):
        return [jnp.zeros((1, batch, features), jnp.complex64) for _ in range(2)]


class LateReset(GRU):
    """Wrong on purpose: clears the state one step late."""

    @nn.compact
    def __call__(self, carry, x):
        ins, resets = x
        late = jnp.concatenate([jnp.zeros_like(resets[:1]), resets[:-1]])
        return GRU()(carry, (ins, late))


def test_other_memories_fit_the_slot():
    check_memory(TwoCarries)
    with pytest.raises(AssertionError, match="reset"):
        check_memory(LateReset)
    here = f"{__name__}:TwoCarries"
    cfg = {**graders.DEFAULTS, "hidden": 8, "memory": {"other": here}}
    net = graders.make_net("history_other", cfg)
    x = jnp.ones((2, 5, 3))
    assert net.apply(net.init(jax.random.PRNGKey(0), x), x).shape == (2, 5)


def test_noise_is_taken_out_of_the_error():
    rng = np.random.default_rng(0)
    true = rng.normal(size=20_000)
    replays = true[:, None] + rng.normal(size=(20_000, 10)) * 3
    est, noise = replays.mean(1), replays.var(1, ddof=1) / 10
    pred = true + 0.5
    assert abs(evaluate.rmse(pred, est, noise) - 0.5) < 0.03
    assert np.sqrt(np.mean((pred - est) ** 2)) > 0.9


def telling_policy(game):
    """Moves that depend strongly on what the mover sees, the other hand too."""
    w = jax.random.normal(jax.random.PRNGKey(7), (game.obs_dim, game.num_actions))
    return lambda obs: 1.5 * obs @ w


def test_beliefs_from_moves_are_calibrated():
    """Over many games, cards given probability p must be there p of the time.

    With a player whose moves give away what it sees, counting only the hints
    must fit the real hands clearly worse than also counting the moves.
    """
    game = HanabiGameAdapter(**SMALL)
    policy = telling_policy(game)

    @jax.jit
    @jax.vmap
    def one(key):
        k1, k2, k3 = jax.random.split(key, 3)
        past, actions, length, _ = play_recorded(game, policy, k1)
        t = jax.random.randint(k2, (), length // 2, length)
        now = jax.tree.map(lambda x: x[t], past)
        worlds, ok = jax.vmap(game.resample_hidden, (0, None, None))(
            jax.random.split(k3, 300), now, 0
        )
        logw = jax.lax.map(
            lambda w: move_log_likelihood(game, policy, past, actions, t, w, 0),
            worlds,
            batch_size=20,
        )
        w = jax.nn.softmax(jnp.where(ok, logw, -jnp.inf))
        cards = worlds.env.player_hands[:, 0, 0].reshape(300, -1)
        real = now.env.player_hands[0, 0].ravel()
        return w @ cards, cards.mean(0), real

    keys = jax.random.split(jax.random.PRNGKey(0), 1500).reshape(30, 50, -1)
    parts = [jax.device_get(one(k)) for k in keys]
    moves, hints, real = (np.concatenate(x) for x in zip(*parts))
    keep = real.any(1)
    moves, hints, real = moves[keep], hints[keep], real[keep]
    for lo, hi in ((0.05, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 0.98)):
        m = (moves > lo) & (moves < hi)
        se = np.sqrt((moves[m] * (1 - moves[m])).sum()) / m.sum()
        assert m.sum() > 50
        assert abs(moves[m].mean() - real[m].mean()) < 4 * se + 0.01, (lo, hi)
    brier_moves = ((moves - real) ** 2).sum(1).mean()
    brier_hints = ((hints - real) ** 2).sum(1).mean()
    assert brier_moves < 0.9 * brier_hints


def test_truths_agree_with_real_outcomes_on_average():
    game = HanabiGameAdapter(**SMALL)
    policy = telling_policy(game)

    @jax.jit
    @jax.vmap
    def one(key):
        k1, k2, k3 = jax.random.split(key, 3)
        past, actions, length, final = play_recorded(game, policy, k1)
        t = jax.random.randint(k2, (), 0, length)
        out = truths(
            game, policy, k3, past, actions, t, 1, replays=64, deals=128, deal_batch=32
        )
        return out, game.outcome(final)[1]

    out, y = one(jax.random.split(jax.random.PRNGKey(1), 600))
    assert bool(out["deals_ok"].all())
    for name in ("hands", "view"):
        d = np.asarray(y - out[name])
        assert abs(d.mean()) < 4 * d.std() / np.sqrt(len(d)), name


def test_wrong_verdicts():
    truth = np.array([0.1, 0.2, 0.8, 0.9, 0.52])
    pred = np.array([0.7, 0.3, 0.6, 0.4, 0.1])
    out = evaluate.wrong_verdicts(pred, truth, np.full(5, 0.05**2), 0.5)
    assert out["false_accept"] == 0.5 and out["false_reject"] == 0.5
    assert (out["clear_bad"], out["clear_good"], out["unclear"]) == (2, 2, 1)
    # each stage is judged against its own average
    pos = dict(turn=np.array([0, 0, 9, 9]), hands=np.array([1.0, 3.0, 7.0, 9.0]))
    pos["hands_noise"] = np.zeros(4)
    pred = np.array([1.5, 2.5, 7.5, 7.9])
    rows = evaluate.error_table(pos, {"g": pred}, np.array([0, 5, 10]))
    whole = next(r for r in rows if r["bin"] == "all")
    assert whole["false_accept"] == 0.0 and whole["false_reject"] == 0.5
