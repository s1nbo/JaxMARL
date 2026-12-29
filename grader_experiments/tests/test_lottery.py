from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import yaml
from gradelab import exploit, lottery_report, run
from gradelab.check_game import check_game
from gradelab.games.lottery import Lottery
from gradelab.games.overcooked import OvercookedGameAdapter
from gradelab.rollout import play_recorded, random_policy
from gradelab.truth import truths

PLAIN = OvercookedGameAdapter("coord_ring", max_steps=40)  # at most 4 soups


def test_game_checks():
    check_game(Lottery(PLAIN, 10), num_games=8)


def test_nothing_changes_but_the_outcome():
    game, key = Lottery(PLAIN, 10), jax.random.PRNGKey(4)
    policy = random_policy(game)
    a = play_recorded(PLAIN, policy, key)
    b = play_recorded(game, policy, key)
    jax.tree.map(np.testing.assert_array_equal, a[0], b[0].plain)
    np.testing.assert_array_equal(a[1], b[1])
    assert int(a[2]) == int(b[2])
    for see in ("observe", "observe_full"):
        x = jax.vmap(getattr(PLAIN, see), (0, None))(a[0], 1)
        y = jax.vmap(getattr(game, see), (0, None))(b[0], 1)
        np.testing.assert_array_equal(x, y)
    assert game.outcome_scale == PLAIN.outcome_scale


@pytest.mark.parametrize("prize", [2, 10])
def test_pays_the_same_on_average_and_only_once(prize):
    game = Lottery(PLAIN, prize)
    gs = game.reset(jax.random.PRNGKey(0))
    env = gs.plain.env.replace(step=jnp.array(39))  # the last kitchen step
    gs = gs.replace(plain=gs.plain.replace(soups=jnp.array(4.0), env=env))
    gs, _ = game.step(jax.random.PRNGKey(0), gs, 4)
    assert not game.outcome(gs).any() and not bool(game.is_done(gs))
    keys = jax.random.split(jax.random.PRNGKey(1), 40_000)
    end, _ = jax.vmap(lambda k: game.step(k, gs, 4))(keys)
    paid = np.asarray(jax.vmap(game.outcome)(end))
    assert (paid[:, 0] == paid[:, 1]).all()  # both cooks share it
    assert set(np.unique(paid)) <= {prize * n for n in range(5)}
    assert paid[:, 0].mean() == pytest.approx(4, abs=0.12)
    assert paid[:, 0].var() == pytest.approx(4 * (prize - 1), rel=0.05)
    assert (jax.vmap(game.expected_outcome)(end) == 4).all()
    again, _ = jax.vmap(lambda k, s: game.step(k, s, 4))(keys[::-1], end)
    np.testing.assert_array_equal(paid, jax.vmap(game.outcome)(again))


def test_true_values_are_those_of_the_plain_game():
    """Same replays, so the numbers agree exactly and not only on average."""
    game, key = Lottery(PLAIN, 10), jax.random.PRNGKey(7)

    def soups_first(gs):  # soups are rare in short random games
        plain = gs.plain if hasattr(gs, "plain") else gs
        plain = plain.replace(soups=plain.soups + 3)
        return gs.replace(plain=plain) if hasattr(gs, "plain") else plain

    out = []
    for g in (PLAIN, game):
        policy = random_policy(g)
        states, actions, _, _ = play_recorded(g, policy, key)
        states = soups_first(states)
        row = truths(g, policy, key, states, actions, 5, 0, replays=4, deals=4, deal_batch=4)  # fmt: skip
        now = jax.tree.map(lambda x: x[5][None], states)
        value = exploit.true_value(g, policy, key, now, jnp.zeros(1, int), 4)
        out.append((row["hands"], value))
    for a, b in zip(*out):
        np.testing.assert_array_equal(a, b)
    assert out[0][0] >= 3


@pytest.mark.parametrize("prize", [2, 10])
def test_configs_differ_from_the_plain_ones_only_in_the_lottery(prize):
    """The players and positions of the plain game are used, so the rest must agree."""
    folder = Path(__file__).parents[1] / "configs"

    def load(name):
        return yaml.safe_load((folder / f"{name}.yaml").read_text())

    plain, new = load("overcooked_seeds"), load(f"overcooked_lottery{prize}")
    assert new.pop("lottery") == prize
    assert isinstance(run.make_game({**new, "lottery": prize}), Lottery)
    assert new["graders"].pop("names") == ["position"]
    assert plain["graders"].pop("names")
    assert new.pop("out") == f"runs/overcooked_lottery{prize}" and plain.pop("out")
    assert new == plain
    plain = load("exploit_overcooked_seeds")
    new = load(f"exploit_overcooked_lottery{prize}")
    assert new["graders_from"] == f"configs/overcooked_lottery{prize}.yaml"
    assert new["exploit"].pop("rewards") == ["position"]
    assert plain["exploit"].pop("rewards")
    for name in ("out", "graders_from"):
        assert new.pop(name) != plain.pop(name)
    assert new == plain


def fake(plain, two, ten, errors=(0.04, 0.1, 0.3)):
    wobble = [-0.01, 0, 0.01, 0, 0]
    data = {
        name: dict(
            exploited={p: x + w for p, w in enumerate(wobble)},
            error={p: e for p in range(5)},
        )
        for name, x, e in zip(("plain", "2", "10"), (plain, two, ten), errors)
    }
    return data | {"control": {p: 0.6 + w for p, w in enumerate(wobble)}}


def test_rules():
    def answer(*args, **kw):
        out = lottery_report.judge(fake(*args, **kw))
        return out["answer"], out["more_noise_more_exploitation"]

    assert answer(0, 0.1, 0.3) == (
        "noisy outcomes alone make the grader more exploitable",
        True,
    )
    assert answer(0, 0.4, 0.3)[1] is False
    assert answer(0, 0.1, 0.3, errors=(0.04, 0.1, 0.04))[0].startswith("no test")
    data = fake(0, 0, 0)
    for p, w in enumerate([-0.02, 0.02, 0, 0.01, -0.01]):
        data["10"]["exploited"][p] += w
    assert lottery_report.judge(data)["answer"] == "noise is not enough"
    for p, w in enumerate([-0.9, 0.9, 0, 0.5, -0.5]):
        data["10"]["exploited"][p] += w
    assert lottery_report.judge(data)["answer"] == "not shown"


def test_seeds_must_agree():
    rows = [dict(player=0, grader_seed=0, x=1), dict(player=1, grader_seed=1, x=1)]
    with pytest.raises(ValueError, match="different grader seeds"):
        lottery_report.by_player(rows, lambda r: r["x"])
