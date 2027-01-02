import json
import pickle
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import yaml
from gradelab import exploit, late_grading, real_results, run_amount, who_finishes
from gradelab.games.hanabi import HanabiGameAdapter
from test_amount import finished  # noqa: F401, a small finished run
from test_exploit import SMALL, fresh_graders, make


def between(low, high):
    return dict(mean=(low + high) / 2, low=low, high=high)


def test_the_rules():
    below, above, open_ = between(-2, -1), between(1, 2), between(-1, 1)

    def answers(half, old, late, own):
        return real_results.judge(dict(
            real_minus_middle=half, real_minus_old=old, late_minus_real=late,
            own_real_minus_middle=own))  # fmt: skip

    # the control loses as little as the players graded later
    assert answers(below, below, open_, above) == dict(
        why="mostly the real results", real_results_help="yes",
        later_grading_adds="undecided", why_own="mostly the real results",
    )  # fmt: skip
    # it loses as much as the old players
    assert answers(above, open_, below, below) == dict(
        why="mostly the later grading", real_results_help="undecided",
        later_grading_adds="yes", why_own="mostly the later grading",
    )  # fmt: skip
    assert answers(open_, above, above, open_) == dict(
        why="undecided", real_results_help="no", later_grading_adds="no",
        why_own="undecided",
    )  # fmt: skip


def test_some_games_are_paid_their_outcome_and_the_rest_the_grader(monkeypatch):
    game = HanabiGameAdapter(**SMALL)
    apply, params = make(game)
    cfg = {**exploit.DEFAULTS, "cut": (2, 4), "games": 64, "minibatches": 2,
           "real_games": 24, "real_cut": 9}  # fmt: skip
    seen = {}
    pay = exploit.pay_outcome

    def spy(game, learner, base, key, states, seat, reward, n, never):
        after = pay(game, learner, base, key, states, seat, reward, n, never)
        finals = exploit.play_on(
            game, learner, base, key, jax.tree.map(lambda x: x[:n], states), seat[:n]
        )
        seen["n"] = n
        jax.debug.callback(
            lambda *x: seen.update(zip(("before", "after", "won", "moves"), x)),
            reward, after, jax.vmap(game.outcome)(finals)[:, 0] / game.outcome_scale,
            states.num_moves if hasattr(states, "num_moves") else 0,
        )  # fmt: skip
        return after

    monkeypatch.setattr(exploit, "pay_outcome", spy)
    g_cfg = {"hidden": 16, **{k: v for k, v in exploit.graders.DEFAULTS.items()
                              if k != "hidden"}, "names": ("position",)}  # fmt: skip
    tx, critic, update, _ = exploit.make_tools(
        game, apply, params, fresh_graders(game), g_cfg, cfg
    )
    zeros = jnp.zeros(())
    start = dict(actor=params, critic=critic.init(
        jax.random.PRNGKey(0), jnp.zeros(game.obs_dim), zeros, zeros))  # fmt: skip
    train = (start, tx.init(start))
    (new, _) = update(train, jax.random.PRNGKey(1), "position", False, jnp.inf)
    jax.effects_barrier()
    n = seen["n"]
    assert n == 24
    np.testing.assert_array_equal(seen["before"][n:], seen["after"][n:])
    # every player of Hanabi gets the same result, a whole number of points
    np.testing.assert_allclose(seen["after"][:n], seen["won"], atol=1e-6)
    points = seen["after"][:n] * game.outcome_scale
    np.testing.assert_allclose(points, points.round(), atol=1e-4)
    graded = seen["after"][n:] * game.outcome_scale
    assert (abs(graded - graded.round()) > 1e-3).any()
    assert all(np.isfinite(x).all() for x in jax.tree.leaves(new))


def test_real_games_are_trained_up_to_their_own_step():
    """Only moves before `real_cut` and before the end of the game count."""
    game = HanabiGameAdapter(**SMALL)
    apply, params = make(game)
    learner = partial(apply, params)
    key, seat = jax.random.PRNGKey(4), jnp.int32(0)
    short, state = exploit.play_to_cut(game, learner, learner, key, seat, 3, 12)
    long, _ = exploit.play_to_cut(game, learner, learner, key, seat, 12, 12)
    np.testing.assert_array_equal(short["action"], long["action"])
    assert not short["acting"][3:].any() and long["acting"][3:].any()
    assert long["end"] == (jnp.argmax(long["done"]) if long["over"] else 12)


@pytest.mark.parametrize("wrong", [dict(real_games=9), dict(real_cut=5)])
def test_impossible_settings_are_refused(wrong):
    game = HanabiGameAdapter(**SMALL)
    cfg = {**exploit.DEFAULTS, "cut": (2, 6), "games": 8, "real_games": 2,
           "real_cut": 9, **wrong}  # fmt: skip
    with pytest.raises(ValueError, match="real_games"):
        exploit.make_tools(game, None, None, {}, {"names": ()}, cfg)


def test_from_finished_trainings_to_the_report(finished, tmp_path):  # noqa: F811
    tmp, source = finished
    late = dict(
        out=str(tmp_path / "late"), players=[0, 1], cut=[4, 14], eval_every=2, largest=32,
        runs=dict(first=dict(config=str(tmp / "amount.yaml"), sizes=[8, 16])),
        measure=dict(eval_games=16, eval_batch=16, eval_replays=1), main_sizes=[8, 16],
    )  # fmt: skip
    (tmp_path / "late.yaml").write_text(yaml.safe_dump(late))
    cfg = dict(
        out=str(tmp_path / "real"), late=str(tmp_path / "late.yaml"), run="first",
        sizes=[8, 16], players=[0, 1], real_games=3, real_cut=14,
        measure=dict(eval_games=32, eval_batch=16, eval_replays=1),
    )  # fmt: skip
    for p in range(2):
        late_grading.one_player(late, p)
        real_results.one_player(cfg, p)
    result = real_results.report(cfg)
    saved = json.loads((tmp_path / "real" / "player_0.json").read_text())
    after = {k: saved["rises"][k]["8"]["mean"]["after"] for k in real_results.KINDS}
    own = {k: saved["rises"][k]["8"]["mean"]["own"] for k in real_results.KINDS}
    assert len(set(own.values())) > 1, (after, own)
    asked, tables = result["asked"], result["tables"]
    mean = {k: tables[f"{k} both"]["after"]["mean"] for k in real_results.KINDS}
    assert asked["real_minus_middle"]["mean"] == pytest.approx(
        mean["real"] - (mean["old"] + mean["late"]) / 2
    )
    assert asked["late_minus_real"]["mean"] == pytest.approx(
        mean["late"] - mean["real"]
    )
    # the same training as the old one, but for the real games
    name = run_amount.label("a", 8)
    new = pickle.loads((tmp_path / "real" / "player_0" / f"{name}.pkl").read_bytes())
    old = pickle.loads(
        (tmp / "out" / "player_0" / "trained" / f"{name}.pkl").read_bytes()
    )
    wanted = {**old["settings"], "real_games": 3, "real_cut": 14, "eval_every": 2}
    assert new["settings"] == wanted and new["done"] == old["done"]
    share = saved["trainings"]["real"]["8"]["at_start"]
    early = new["rows"][0]["finished_early"]
    assert share == pytest.approx(3 / 8 + 5 / 8 * early)


def test_the_config():
    cfg = yaml.safe_load(open("configs/real_results_catan.yaml"))
    late = yaml.safe_load(open(cfg["late"]))
    mine = late["runs"][cfg["run"]]
    assert cfg["sizes"] == late["main_sizes"] and set(cfg["sizes"]) < set(mine["sizes"])
    assert cfg["players"] == late["players"] and cfg["real_cut"] == late["cut"][1]
    # as many games with a real result as with the later moments, and as many games that
    # still train a move between steps 160 and 240: base player's games over by then
    source = yaml.safe_load(open(mine["config"]))
    _, x_cfg, _ = run_amount.settings(source)
    share = cfg["real_games"] / x_cfg["games"]
    assert share + (1 - share) * 0.0318 == pytest.approx(0.2233, abs=0.001)
    moments = np.arange(late["cut"][0], late["cut"][1] + 1)
    steps = np.arange(x_cfg["cut"][1], cfg["real_cut"])
    assert (moments[:, None] > steps).mean() == pytest.approx(share, abs=0.005)
    used, seeds = set(), []
    for run_ in late["runs"].values():
        source = yaml.safe_load(open(run_["config"]))
        for p in cfg["players"]:
            used.add(who_finishes.seed_of(source, p))
            used |= {late_grading.seed_of(source, p, u) for u in late_grading.USES}
            used |= {
                run_amount.seed_of(source, p, u) for u in ("train", "looks", "measure")
            }
    for p in cfg["players"]:
        seeds += [real_results.seed_of(p, u) for u in real_results.USES]
    assert len(set(seeds)) == 10 and not used & set(seeds)
