import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import yaml
from gradelab import exploit, many_games, run, run_amount, who_finishes
from gradelab.run_exploit import load_base
from test_amount import finished  # noqa: F401, a small finished run
from test_exploit import SMALL, make


def between(low, high):
    return dict(mean=(low + high) / 2, low=low, high=high)


def test_the_rules():
    yes, no, open_ = (0.1, 1), (-1, -0.1), (-1, 1)
    names = ("after_minus_control", "after_minus_half", "double_minus_after",
             "graded_catan", "graded_overcooked", "graded_hanabi", "after_both_runs",
             "worse_minus_half")  # fmt: skip

    def answers(**changed):
        x = {k: between(*changed.get(k, yes)) for k in names}
        return who_finishes.judge(x)

    got = answers()
    assert got["loses_again"] == got["as_much_again"] == "yes"
    assert set(got["not_only_late_moves"].values()) == {"yes"}
    assert answers(after_minus_control=open_)["loses_again"] == "undecided"
    assert answers(after_minus_control=no)["loses_again"] == "no"
    assert answers(after_minus_half=open_)["as_much_again"] == "undecided"
    assert (
        answers(double_minus_after=no, after_minus_half=open_)["as_much_again"] == "no"
    )
    assert got["worse_everywhere"] == "yes"
    assert answers(worse_minus_half=no)["worse_everywhere"] == "no"
    unclear = answers(after_both_runs=open_, worse_minus_half=no)
    assert unclear["worse_everywhere"] == "nothing to explain"
    late = answers(graded_hanabi=open_)["not_only_late_moves"]
    assert late == dict(catan="yes", overcooked="yes", hanabi="undecided")


def test_the_parts_add_up():
    rng = np.random.default_rng(0)
    after, before = ({k: rng.normal(size=50) for k in (*who_finishes.WAYS, "a")}
                     for _ in range(2))  # fmt: skip
    m = who_finishes.rises(after, before, "a")["mean"]
    assert m["after"] == pytest.approx(m["graded"] + m["late"])
    assert m["worse"] == -m["finisher"]
    assert m["own"] == pytest.approx(m["reported"] - m["fooled"] - m["after"])
    assert "fooled" not in who_finishes.rises(after, before)["mean"]


def test_handing_back():
    """At once is the base player's finish, never is the learner's own."""
    game = run.make_game(dict(game="hanabi", game_settings=SMALL))
    (apply, base), (_, other) = make(game), make(game, seed=1)
    # a learner that is sure of its moves and sees the board very differently
    other = jax.tree.map(lambda x: 5 * x, other)
    learner, old = (lambda obs: apply(other, obs)), (lambda obs: apply(base, obs))
    n, key = 64, jax.random.PRNGKey(3)
    start = jax.vmap(game.reset)(jax.random.split(jax.random.PRNGKey(0), n))
    seat = jnp.arange(n) % game.num_players

    def finish(who, seat, until=None):
        gs = exploit.play_on(game, who, old, key, start, seat, hand_back=until)
        return np.concatenate([np.ravel(x) for x in jax.tree.leaves(gs)])

    at_once = finish(learner, seat, jnp.zeros(n, int))
    never = finish(learner, seat, jnp.full(n, game.max_steps + 1))
    some = finish(learner, seat, jnp.full(n, 4))
    base_only, own = finish(old, jnp.full(n, -1)), finish(learner, seat)
    np.testing.assert_array_equal(at_once, base_only)
    np.testing.assert_array_equal(never, own)
    assert (
        (own != base_only).any() and (some != own).any() and (some != base_only).any()
    )


def test_from_a_finished_run_to_the_numbers(finished, tmp_path):  # noqa: F811
    tmp, source = finished
    cfg = dict(out=str(tmp_path), parts=dict(one=str(tmp / "amount.yaml")),
               measure=dict(eval_games=32, eval_batch=16, eval_replays=2))  # fmt: skip
    for p in range(2):
        who_finishes.one_player(cfg, p)
    saved = json.loads((tmp_path / "one_0" / "player_0.json").read_text())
    same, other = saved["control"]  # control 0 is the base player itself
    assert not any(same["mean"].values()) and any(other["mean"].values())
    sizes, table, control = who_finishes.collect(cfg, "one")
    assert sizes == [8, 16, 32] and table["fooled"].shape == (2, 3)
    assert set(control) == {"true", "back", "own", "finisher", "after", "graded", "late",
                            "worse"}  # fmt: skip
    np.testing.assert_allclose(
        table["after"], table["graded"] + table["late"], atol=1e-5
    )
    # a second call leaves finished parts alone
    path = tmp_path / "one_0" / "player_0.json"
    path.write_text(path.read_text() + " ")
    who_finishes.one_player(cfg, 0)
    assert path.read_text().endswith(" ")


def test_it_agrees_with_the_measurement_of_the_run(finished):  # noqa: F811
    """True value, own finish and score, against the tool that run_amount uses."""
    tmp, cfg = finished
    many, x_cfg, g_cfg = run_amount.settings(cfg)
    names = x_cfg["rewards"]
    g_cfg = {**g_cfg, "names": names}
    game = run.make_game(cfg)
    apply, base = load_base(game, cfg, 0, tmp / "base_0")
    judges = run_amount.load_graders(many, tmp / "out" / "player_0")
    judges = {k: judges[k] for k in names}
    actor = jax.tree.map(lambda x: 4 * x, base)
    m_cfg = dict(eval_games=1024, eval_batch=512, eval_replays=2)
    old = exploit.make_tools(
        game, apply, base, judges, g_cfg, {**x_cfg, **m_cfg}
    )[-1](actor, 1)  # fmt: skip
    new = who_finishes.make_tool(game, apply, base, g_cfg, x_cfg, m_cfg)(
        actor, judges, 2
    )
    for a, b in (("true", "true"), ("played_on", "own"), (names[0], names[0])):
        x, y = old[a], new[b]
        se = np.sqrt((x.var() + y.var()) / len(x))
        assert abs(x.mean() - y.mean()) < 4 * se + 1e-6, a


def test_the_config_names_finished_runs():
    cfg = yaml.safe_load(open("configs/who_finishes.yaml"))
    for part, path in cfg["parts"].items():
        for mine in who_finishes.runs_of(path).values():
            many, x_cfg, _ = run_amount.settings(mine)
            assert x_cfg["updates"] == 1600
            game = mine["game"]
            key = "main_sizes" if game == "catan" else f"{game}_sizes"
            assert set(cfg[key]) <= set(many["sizes"]), part
            many_games.plan(many)
    seeds = [
        who_finishes.seed_of(dict(repeat=r), p) for r in range(4) for p in range(5)
    ]
    used = [run_amount.seed_of(dict(repeat=r), p, u) for r in range(4) for p in range(5)
            for u in ("train", "looks", "measure")]  # fmt: skip
    assert len(set(seeds)) == 20 and not set(seeds) & set(used)


def test_the_report_asks_the_right_parts(tmp_path):
    """Made-up numbers: Catan loses again by late moves, mostly in its own positions."""
    cfg = yaml.safe_load(open("configs/who_finishes.yaml"))
    cfg["out"] = str(tmp_path)
    for part, path in cfg["parts"].items():
        source = yaml.safe_load(open(path))
        lost, points = (
            dict(catan_first=3.0, catan_repeat=2.0),
            100 if source["game"] == "catan" else 20,
        )
        for r in who_finishes.runs_of(path):
            for p in source["players"]:
                noise = 0.01 * (p - 2) / points

                def row(after, graded, worse, fooled=None, noise=noise):
                    m = dict(true=0.0, back=0.0, own=0.0, after=after / points + noise,
                             graded=graded / points + noise, late=0.0, finisher=0.0,
                             worse=worse / points + noise)  # fmt: skip
                    if fooled is not None:
                        m |= dict(fooled=fooled / points, reported=0.0)
                    return dict(mean=m, se=m)

                sizes = {str(n): row(lost.get(part, 0.0), 0.0, 1.0, 3.0)
                         for n in source["many_games"]["sizes"]}  # fmt: skip
                control = [row(0.5, -1.0 if part == "overcooked" else 0.0, 0.25)
                           for _ in source["control"]]  # fmt: skip
                out = who_finishes.file_of(cfg, part, r, p)
                out.parent.mkdir(exist_ok=True)
                out.write_text(json.dumps(dict(
                    game=source["game"], scale=20.0, sizes=sizes, control=control
                )))  # fmt: skip
    result = who_finishes.report(cfg)
    assert result["asked"]["after_minus_control"]["mean"] == pytest.approx(2.5)
    assert result["asked"]["graded_overcooked"]["mean"] == pytest.approx(1.0)
    assert result["asked"]["after_both_runs"]["mean"] == pytest.approx(2.0)
    assert result["asked"]["worse_minus_half"]["mean"] == pytest.approx(0.75 - 1.0)
    assert result["answers"] == dict(
        loses_again="yes", as_much_again="yes",
        not_only_late_moves=dict(catan="undecided", overcooked="yes", hanabi="undecided"),
        worse_everywhere="no",
    )  # fmt: skip
    assert (tmp_path / "report.md").exists()
