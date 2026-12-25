import jax
import jax.numpy as jnp
from gradelab import graders
from gradelab.models.memory import GRU, check_memory
from gradelab.s5_memory import S5

S5_PATH = {"s5": "gradelab.s5_memory:S5"}


def n_params(module, features=256):
    x = jnp.zeros((1, 1, features)), jnp.zeros((1, 1), bool)
    start = module.initialize_carry(1, features)
    shapes = jax.eval_shape(module().init, jax.random.PRNGKey(0), start, x)
    return sum(p.size for p in jax.tree.leaves(shapes))


def test_s5_fits_the_slot():
    check_memory(S5)


def test_s5_is_about_as_large_as_the_gru():
    assert 1.2 < n_params(S5) / n_params(GRU) < 1.4


def test_s5_grader_learns_to_remember():
    """The outcome is shown at the first step only, so a grader needs memory."""

    def make_games(key, n, time=30):
        k1, k2 = jax.random.split(key)
        outcome = jax.random.bernoulli(k1, 0.5, (n,)).astype(jnp.float32)
        full = jax.random.normal(k2, (n, time, 4)).at[:, :, 0].set(0)
        full = full.at[:, 0, 0].set(2 * outcome - 1)
        alive = jnp.ones((n, time), bool)
        return graders.Games(full, jnp.zeros((n, time)), alive, outcome)

    names = ("position", "history_s5")
    cfg = {**graders.DEFAULTS, "names": names, "memory": S5_PATH, "hidden": 64}
    cfg |= dict(rounds=20, games_per_round=256, batch_games=32)
    params = graders.train_graders(cfg, make_games, 4, 0, log=lambda _: None)
    games = make_games(jax.random.PRNGKey(99), 500)

    def late_error(name):
        pred = graders.predict(name, params, cfg, games, 4)
        return float(((pred - games.outcome[:, None])[:, 15:] ** 2).mean())

    # always answering 0.5 gives 0.25
    assert late_error("position") > 0.2
    assert late_error("history_s5") < 0.05
