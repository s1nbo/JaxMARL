import jax
import jax.numpy as jnp
import numpy as np
import pytest
from gradelab import graders
from gradelab.models.memory import GRU, check_memory
from gradelab.models.nets import Grader
from gradelab.models.transformer import Transformer
from test_s5_memory import n_params


class Short(Transformer):
    window: int = 4


def test_transformer_fits_the_slot():
    check_memory(Transformer)


def test_transformer_is_about_as_large_as_s5():
    assert 1.2 < n_params(Transformer) / n_params(GRU) < 1.4


def run(cls, params, x, resets, carry=None):
    carry = carry or cls.initialize_carry(x.shape[1], x.shape[2])
    return cls().apply(params, carry, (x, resets))


@pytest.fixture(scope="module")
def setup():
    x = jax.random.normal(jax.random.PRNGKey(1), (12, 3, 8))
    no = jnp.zeros((12, 3), bool)
    start = Transformer.initialize_carry(3, 8)
    return Transformer().init(jax.random.PRNGKey(0), start, (x, no)), x, no


def test_step_by_step_equals_the_whole_game(setup):
    """With resets at different steps in every row, and a cache that overflows."""
    params, x, no = setup
    resets = no.at[5, 0].set(True).at[2, 1].set(True).at[9, 1].set(True)
    for cls in (Transformer, Short):
        _, whole = run(cls, params, x, resets)
        carry, steps = None, []
        for t in range(len(x)):
            carry, y = run(cls, params, x[t : t + 1], resets[t : t + 1], carry)
            steps.append(y)
        np.testing.assert_allclose(jnp.concatenate(steps), whole, atol=1e-5)


def test_the_window_ends_where_it_should(setup):
    params, x, no = setup
    # one layer looks 3 steps further back than itself, two layers 6. The change is
    # not the same for all features, because the layer norms would take that out.
    changed = x.at[0].add(jnp.arange(8.0))
    before, after = (run(Short, params, a, no)[1] for a in (x, changed))
    differs = np.abs(np.asarray(before - after)).max((1, 2)) > 1e-6
    assert differs[:7].all() and not differs[7:].any()
    before, after = (run(Transformer, params, a, no)[1] for a in (x, changed))
    assert (np.abs(np.asarray(before - after)).max((1, 2)) > 1e-6).all()


def test_order_of_the_past_matters(setup):
    """Without positions, attention would see the past as an unordered set."""
    params, x, no = setup
    swapped = x.at[jnp.array([2, 3])].set(x[jnp.array([3, 2])])
    a, b = (run(Transformer, params, v, no)[1][-1] for v in (x, swapped))
    assert np.abs(np.asarray(a - b)).max() > 1e-4


def test_whole_games_need_no_cache():
    x = jax.random.normal(jax.random.PRNGKey(0), (2, 6, 5))
    net = Grader(Transformer, 16)
    params = net.init(jax.random.PRNGKey(1), x)
    # the head starts at zero, which would hide any difference
    params = jax.tree.map(lambda p: p + 0.1, params)
    cached, _ = net.apply(params, x, Transformer.initialize_carry(2, 16))
    np.testing.assert_allclose(net.apply(params, x), cached, atol=1e-5)


def recall_games(key, n, time=30):
    """The outcome is shown at the first step only, so a grader needs memory."""
    k1, k2, k3 = jax.random.split(key, 3)
    outcome = jax.random.bernoulli(k1, 0.5, (n,)).astype(jnp.float32)
    full = jax.random.normal(k2, (n, time, 4)).at[:, :, 0].set(0)
    full = full.at[:, 0, 0].set(2 * outcome - 1)
    alive = jnp.arange(time) < jax.random.randint(k3, (n, 1), 12, 17)
    return graders.Games(full, jnp.zeros((n, time)), alive, outcome)


def test_transformer_grader_learns_to_remember():
    names = ("position", "history_transformer")
    cfg = {**graders.DEFAULTS, "names": names, "hidden": 64}
    cfg |= dict(rounds=20, games_per_round=256, batch_games=32)
    params = graders.train_graders(cfg, recall_games, 4, 0, log=lambda _: None)
    games = recall_games(jax.random.PRNGKey(99), 500)

    def late_error(name):
        pred = graders.predict(name, params, cfg, games, 4)
        return float(((pred - games.outcome[:, None])[:, 8:12] ** 2).mean())

    # always answering 0.5 gives 0.25
    assert late_error("position") > 0.2
    assert late_error("history_transformer") < 0.05


def close(a, b, atol):
    jax.tree.map(lambda x, y: np.testing.assert_allclose(x, y, atol=atol), a, b)


def test_rates_trained_together_equal_rates_trained_alone():
    cfg = {**graders.DEFAULTS, "hidden": 8, "rounds": 2, "games_per_round": 16}
    cfg |= dict(epochs=1, batch_games=8)

    def train(*names, **more):
        args = {**cfg, "names": names, **more}, recall_games, 4, 0
        return graders.train_graders(*args, log=lambda _: None)

    both = train("history_gru", "history_gru@0.01")
    close(both["history_gru"], train("history_gru")["history_gru"], 1e-6)
    alone = train("history_gru", lr=0.01)["history_gru"]
    close(both["history_gru@0.01"], alone, 1e-6)
    with pytest.raises(AssertionError):
        close(both["history_gru"], alone, 1e-3)


def test_trimming_changes_no_grader():
    cfg = {**graders.DEFAULTS, "hidden": 8, "rounds": 2, "games_per_round": 16}
    cfg |= dict(epochs=1, batch_games=8, names=["position", "history_transformer"])
    games = recall_games(jax.random.PRNGKey(0), 16)
    assert graders.trim(games, 8).alive.shape == (16, 16)
    assert graders.trim(games, 128).alive.shape == (16, 30)
    whole, cut = (
        graders.train_graders(
            {**cfg, "trim": trim},
            lambda k, n: recall_games(k, n, time=200),
            4, 0, log=lambda _: None,
        )
        for trim in (False, True)
    )  # fmt: skip
    close(whole, cut, 1e-5)
    with pytest.raises(ValueError, match="score_fit"):
        train_cfg = {**cfg, "names": ["score_fit"], "trim": True}
        graders.train_graders(train_cfg, recall_games, 4, 0)
