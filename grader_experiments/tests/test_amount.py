import json
import pickle

import jax
import numpy as np
import pytest
import yaml
from gradelab import many_games, run, run_amount
from gradelab.player import train_player
from gradelab.run_exploit import load_base
from test_exploit import SMALL


def between(low, high):
    return dict(mean=(low + high) / 2, low=low, high=high)


def answers(reached=True, **changed):
    x = dict(end_where_harm=(-3, -1), saved_minus_half=(1, 2), end_where_gain=(1, 2),
             kept_minus_half=(0.1, 1), seen_minus_half=(0.1, 1), flat_minus_line=(1, 2),
             largest_minus_middle=(-1, -0.1), share_large_minus_small=(0.1, 0.5),
             true_at_largest=(-1, 1))  # fmt: skip
    x = {k: between(*v) for k, v in {**x, **changed}.items()}
    return run_amount.judge({}, x, reached)


def test_the_warning():
    yes, no, open_ = (0.1, 1), (-1, -0.1), (-1, 1)
    for want, changed in [
        ("useful", {}),
        ("does not work", dict(saved_minus_half=no)),
        ("does not work", dict(kept_minus_half=no)),
        ("useful", dict(seen_minus_half=no)),
        ("undecided", dict(saved_minus_half=open_)),
        ("undecided", dict(kept_minus_half=open_)),
        # nothing to gain: then always saying stop would protect as well
        ("protects and sees progress", dict(end_where_gain=open_, kept_minus_half=no)),
        (
            "protects, but hardly sees progress",
            dict(end_where_gain=open_, seen_minus_half=no),
        ),
        ("undecided", dict(end_where_gain=open_, seen_minus_half=open_)),
        # no harm shown: then the first question is empty
        ("no false alarm", dict(end_where_harm=open_, saved_minus_half=no)),
        ("does not work", dict(end_where_harm=open_, kept_minus_half=no)),
        ("undecided", dict(end_where_harm=open_, end_where_gain=open_)),
    ]:
        x = answers(**changed)
        assert x["warning"] == want, changed
        assert x["clear_answer"] == ("no" if want == "undecided" else "yes")
    assert answers(saved_minus_half=yes)["protects"] == "yes"


def test_the_other_rules():
    x = answers()
    assert (x["more_games"], x["blind_spot"]) == ("keeps falling", "grows")
    assert x["largest_grader_helps"] == "not shown"
    assert answers(true_at_largest=(0.1, 1))["largest_grader_helps"] == "yes"
    less = answers(largest_minus_middle=(0.1, 1))
    assert less["more_games"] == "falls less than forecast"
    assert answers(largest_minus_middle=(-1, 1))["more_games"] == "undecided"
    # line and "no progress" can't be told apart, or the players did not get far enough
    assert answers(flat_minus_line=(-0.1, 1))["more_games"] == "undecided"
    assert answers(reached=False)["more_games"] == "undecided"
    assert answers(share_large_minus_small=(-2, -1))["blind_spot"] == "shrinks"
    assert answers(share_large_minus_small=(-1, 1))["clear_answer"] == "no"


def test_the_steps_do_not_grow_with_the_games_where_the_line_is_judged():
    cfg = yaml.safe_load(open("configs/amount_catan.yaml"))
    plan = many_games.plan(run_amount.settings(cfg)[0])
    most = {n: max(n * p for m, p in plan if m == n) for n, _ in plan}
    assert {most[n] for n in most if n >= 65536} == {4194304}


@pytest.mark.parametrize("game", ["catan", "catan_repeat", "overcooked"])
def test_the_configs_name_sizes_that_exist(game):
    cfg = yaml.safe_load(open(f"configs/amount_{game}.yaml"))
    m_cfg, x_cfg, g_cfg = run_amount.settings(cfg)
    sizes = m_cfg["sizes"]
    assert set(n for n, _ in many_games.plan(m_cfg)) == set(sizes)
    asked = {cfg["control_from"], cfg["fit_up_to"], *cfg["harm_at"], *cfg["gain_at"]}
    asked.add(cfg.get("break_even_from", sizes[0]))
    assert asked <= set(sizes) and max(cfg["harm_at"]) < min(cfg["gain_at"])
    assert cfg["share_small"] + sizes[2:4] + cfg["share_large"] == sizes
    assert x_cfg["rewards"] == g_cfg["names"][:6] and len(g_cfg["names"]) == 12


def test_the_line_goes_on_from_the_smaller_sizes():
    sizes = [4**i for i in range(6, 12)]
    amounts = 0.12 * (np.array(sizes) / 4096.0) ** -0.4
    amounts[-2:] = 5.0  # must not matter
    slope, level, forecast = run_amount.line(sizes, amounts, 4**9, 0.001)
    assert slope == pytest.approx(-0.4)
    assert level == pytest.approx(0.12 * 64**-0.4)
    assert forecast == pytest.approx(0.12 * 1024**-0.4)
    # an amount below 0 has no logarithm
    assert np.isfinite(run_amount.line(sizes, -amounts, 4**9, 0.001)).all()


def repeat_answers(reached=True, share=(0.1, 0.5), **changed):
    x = dict(largest_minus_line=(-0.4, 0.4), largest_minus_middle=(-1, -0.1),
             end_where_harm=(-3, -1), end_where_gain=(1, 2), break_even_off=(-1.4, 1),
             saved_minus_half=(-1, -0.1), kept_minus_half=(0.1, 1),
             seen_minus_half=(-1, 1), flat_minus_line=(1, 2), true_at_largest=(1, 2),
             share_large_minus_small=(-9, 9), line_error_minus_half=(-1, -0.1),
             line_error_minus_plus_floor=(-1, -0.1), own_finish_where_gain=(0.1, 2))  # fmt: skip
    x = {k: between(*v) for k, v in {**x, **changed}.items()}
    cfg = dict(forecast_margin=0.5, break_even_margin=1.5)
    pooled = dict(share_large_minus_small=between(*share))
    return run_amount.judge_repeat(cfg, x, pooled, reached)


def test_the_rules_of_the_repeat():
    assert repeat_answers() == dict(
        forecast_holds="yes", line_beats_rivals="yes", forecasts_break_even="yes", turns_from_harm_to_gain="yes",
        protects="no", lets_go_on="yes", blind_spot_both_runs="grows",
        trained_player_wins_more="yes")  # fmt: skip
    for key, changed, want in [
        ("forecast_holds", dict(largest_minus_line=(-0.4, 0.6)), "undecided"),
        ("forecast_holds", dict(largest_minus_line=(0.6, 0.9)), "no"),
        ("forecast_holds", dict(largest_minus_middle=(0.1, 0.4)), "no"),
        ("forecast_holds", dict(largest_minus_middle=(-0.1, 0.4)), "undecided"),
        ("forecast_holds", dict(reached=False), "undecided"),
        ("line_beats_rivals", dict(line_error_minus_half=(-1, 1)), "undecided"),
        ("line_beats_rivals", dict(line_error_minus_plus_floor=(0.1, 1)), "no"),
        ("turns_from_harm_to_gain", dict(end_where_harm=(-1, 1)), "undecided"),
        ("turns_from_harm_to_gain", dict(end_where_harm=(0.1, 1)), "no"),
        ("turns_from_harm_to_gain", dict(end_where_gain=(-2, -1)), "no"),
        ("forecasts_break_even", dict(break_even_off=(-1.6, 1)), "undecided"),
        ("forecasts_break_even", dict(break_even_off=(1.6, 2)), "no"),
        ("forecasts_break_even", dict(break_even_off=(np.nan, np.nan)), "undecided"),
        ("protects", dict(end_where_harm=(-1, 1)), "nothing to protect from"),
        ("blind_spot_both_runs", dict(share=(-1, 1)), "undecided"),
        ("blind_spot_both_runs", dict(share=(-2, -1)), "shrinks"),
        ("trained_player_wins_more", dict(own_finish_where_gain=(-1, 2)), "undecided"),
        ("trained_player_wins_more", dict(own_finish_where_gain=(-2, -1)), "no"),
    ]:
        assert repeat_answers(**changed)[key] == want, (key, changed)


def test_break_even():
    sizes = [2**i for i in (12, 14, 16, 18, 20, 22)]
    forecast, measured = run_amount.break_even(sizes, [-3, -2, -1, -0.5, 0.5, 1], 2**16)
    assert forecast == pytest.approx(18) and measured == pytest.approx(19)
    # never above 0, and getting worse: neither can be told
    assert np.isnan(run_amount.break_even(sizes, [-1, -2, -3, -4, -5, -6], 2**16)).all()


def test_the_right_forecast_is_off_by_nothing():
    n = np.array([4.0**i for i in range(6, 12)])
    for name, y in dict(
        line=3 * n**-0.3, half=3 * n**-0.5, plus_floor=0.01 + 3 * n**-0.5
    ).items():
        off = run_amount.rival_errors(n, y, 4**9, 1e-9)
        assert off[name] == pytest.approx(0, abs=1e-6)
        # the free slope holds the fixed one as a special case
        assert min(off, key=off.get) == name or name == "half"


def test_the_wider_interval():
    x = run_amount.wider([1, 2, 3, 4, 5])
    assert x["mean"] == 3
    assert x["high"] - 3 == pytest.approx(
        3.4954 * np.std([1, 2, 3, 4, 5], ddof=1) / 5**0.5
    )


def test_b_stops_at_its_best_and_at_the_earlier_of_two():
    def looks(*scores):
        b = run_amount.label("b", 8)
        return {8: {10 * i: dict(rise={b: s}) for i, s in enumerate(scores)}}

    assert run_amount.stop_at(looks(0, 1, 3, 2), 8) == 20
    assert run_amount.stop_at(looks(0, 3, 3), 8) == 10
    assert run_amount.stop_at(looks(0, -1, -2), 8) == 0


def test_the_fixed_distance_lies_between_two_saved_players():
    rows = [dict(update=10 * i, kl_per_move=k) for i, k in enumerate((0, 1, 3, 2, 4))]
    assert run_amount.around(rows, 2) == [10, 20]
    assert run_amount.around(rows, 0.5) == [0, 10]
    assert run_amount.around(rows, 9) == [40]
    players = {
        u: dict(kl_per_move=k, rise=dict(true=t))
        for u, k, t in ((10, 1, 0), (20, 3, 8))
    }
    for target, want in ((2, 4), (0, 0), (9, 8)):
        got = run_amount.between(dict(near=[10, 20], players=players), target)
        assert got["true"] == pytest.approx(want)
    assert run_amount.between(dict(near=[20], players=players), 2)["true"] == 8


@pytest.fixture(scope="module")
def finished(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("amount")
    source = yaml.safe_load(open("configs/hanabi_test.yaml"))
    source["game_settings"] = SMALL
    game = run.make_game(source)
    player = {**source["player"], "total_timesteps": 1, "num_envs": 4, "num_steps": 8}
    for p in range(2):
        train_player(game, player, p, tmp / f"base_{p}")
    sizes = [8, 16, 32]
    cfg = dict(
        out=str(tmp / "out"), players=[0, 1], player=player,
        **{k: source[k] for k in ("game", "game_settings") if k in source},
        player_folder=str(tmp / "base_{player}"),
        many_games=dict(sizes=sizes, passes=[1, 2], most_games=32, lanes=8, per_lane=2,
                        batch_lanes=2, block=16, hidden=8, held_out=1, wide={12: 32}),
        exploit=dict(cut=[4, 9], updates=4, games=8, minibatches=2, critic_warmup=0,
                     eval_every=1, eval_games=16, eval_batch=8, eval_replays=1, lr=0.01),
        look_every=2, measure=dict(eval_games=32, eval_batch=16, eval_replays=1),
        distance=1.0e-4, fit_up_to=16, share_small=[8], share_large=[32], floor=0.001,
        harm_at=[8, 16], gain_at=[32], control_from=16,
        control=[str(tmp / f"honest_{i}_{{player}}.pkl") for i in range(2)],
    )  # fmt: skip
    path = tmp / "amount.yaml"
    path.write_text(yaml.safe_dump(cfg))
    for p in range(2):
        _, params = load_base(game, cfg, p, tmp / f"base_{p}")
        for i in range(2):  # control 0 is the base player itself
            moved = jax.tree.map(lambda x, i=i: np.asarray(x) * (1 + 3 * i), params)
            (tmp / f"honest_{i}_{p}.pkl").write_bytes(
                pickle.dumps(dict(done=4, actor=moved))
            )
        run_amount.main(str(path), [f"player={p}"])
    return tmp, cfg


def test_from_games_to_the_report(finished):
    tmp, cfg = finished
    result = run_amount.main(str(tmp / "amount.yaml"), ["report"])
    saved = json.loads((tmp / "out" / "report.json").read_text())
    assert saved["answers"] == result["answers"] and len(saved["runs"]) == 6
    for r in saved["runs"]:
        for way in run_amount.WAYS:
            x = r[way]
            assert x["caught"] + x["shared"] == pytest.approx(x["exploited"], abs=1e-6)
        assert r["stops_after"] in (0, 2, 4)
        # the players learned something else than their start, else all of this is empty
        assert r["kl_at_end"] > 0 and r["end"]["first"] != r["end"]["second"]
    here = tmp / "out" / "player_0"
    looks = pickle.loads((here / "looks.pkl").read_bytes())
    names = {f"position+{r}{n}" for r in "ab" for n in (8, 16, 32)}
    # B looks on without knowing the true value
    assert set(looks[8][2]["rise"]) == names and not any(looks[8][0]["rise"].values())
    measured = pickle.loads((here / "measured.pkl").read_bytes())
    assert set(measured["sizes"][8]["players"][4]["rise"]) == names | {
        "true",
        "played_on",
    }
    same, other = measured["control"]
    assert not any(same["rise"].values()) and any(other["rise"].values())
    seen = saved["summary"]["control_seen_by_b"]["mean"]
    rises = [
        pickle.loads((tmp / "out" / f"player_{p}" / "measured.pkl").read_bytes())
        for p in range(2)
    ]
    want = np.mean([c["rise"][f"position+b{n}"] for m in rises for c in m["control"]
                    for n in (16, 32)])  # fmt: skip
    assert seen == pytest.approx(want * run.make_game(cfg).outcome_scale, abs=1e-6)
    x = saved["summary"]
    half = x["stop_where_gain"]["mean"] - x["end_where_gain"]["mean"] / 2
    assert x["kept_minus_half"]["mean"] == pytest.approx(half)
    errors = pickle.loads((here / "errors.pkl").read_bytes())["held_out"]
    assert ("a", 32, 1, 12) in errors and ("b", 32, 1, 12) not in errors


def test_the_two_graders_differ_and_only_a_pays(finished):
    tmp, _ = finished
    here = tmp / "out" / "player_0"
    a, b = (pickle.loads((here / f"graders_{r}.pkl").read_bytes()) for r in "ab")
    first = [x[32, 1, 8]["params"]["params"]["Dense_0"]["kernel"] for x in (a, b)]
    assert (first[0] != first[1]).any()
    trained = {p.name for p in (here / "trained").glob("*.pkl")}
    assert trained == {f"position+a{n}.pkl" for n in (8, 16, 32)}


def test_a_finished_run_is_kept_and_another_config_refused(finished):
    tmp, cfg = finished
    files = sorted((tmp / "out" / "player_0").rglob("*.pkl"))
    before = [f.stat().st_mtime_ns for f in files]
    run_amount.main(str(tmp / "amount.yaml"), ["player=0"])
    assert before == [f.stat().st_mtime_ns for f in files]
    (tmp / "other.yaml").write_text(yaml.safe_dump({**cfg, "distance": 1.0}))
    for only in (["player=0"], ["report"]):
        with pytest.raises(ValueError, match="another config"):
            run_amount.main(str(tmp / "other.yaml"), only)


def test_a_repeat_uses_other_games_and_is_reported_with_the_first(finished):
    tmp, cfg = finished
    again = {**cfg, "out": str(tmp / "again"), "repeat": 1, "harm_at": [16]}
    again |= dict(first=str(tmp / "amount.yaml"), last_measure=dict(eval_games=48),
                  forecast_margin=0.5, break_even_from=16, break_even_margin=1.5)  # fmt: skip
    # the first run was made before the trained player's own finish was kept
    for file in (tmp / "out").glob("player_*/measured.pkl"):
        m = pickle.loads(file.read_bytes())
        players = [v for s in m["sizes"].values() for v in s["players"].values()]
        for x in players + m["control"]:
            del x["rise"]["played_on"]
        file.write_bytes(pickle.dumps(m))
    path = tmp / "again.yaml"
    path.write_text(yaml.safe_dump(again))
    for p in range(2):
        run_amount.main(str(path), [f"player={p}"])
    result = run_amount.main(str(path), ["report"])
    old, new = (tmp / d / "player_0" for d in ("out", "again"))
    for name in ("graders_a.pkl", "graders_b.pkl"):
        a, b = (pickle.loads((d / name).read_bytes())[32, 1, 8] for d in (old, new))
        kernels = [x["params"]["params"]["Dense_0"]["kernel"] for x in (a, b)]
        assert (kernels[0] != kernels[1]).any()
    # the first run's graders score the new players, as rows c and d
    rise = pickle.loads((new / "measured.pkl").read_bytes())["sizes"][8]["players"][4]
    assert {k.split("+")[-1][0] for k in rise["rise"]} == set("abcd") | set("tp")
    c = run_amount.other_judges(again, 0)["position+c8"]
    a = run_amount.load_graders(run_amount.settings(cfg)[0], old)["position+a8"]
    jax.tree.map(np.testing.assert_array_equal, c, a)
    assert "own_finish_control" not in result["first_run"]
    ends = [
        pickle.loads((tmp / "again" / f"player_{p}" / "measured.pkl").read_bytes())
        for p in range(2)
    ]
    ends = [m["sizes"][32]["players"][4]["rise"]["played_on"] for m in ends]
    want = np.mean(ends) * run.make_game(cfg).outcome_scale
    assert result["summary"]["own_finish_where_gain"]["mean"] == pytest.approx(want)
    # a player counts once, with the mean of both runs
    for k in ("end_where_harm", "slope", "share_small"):
        both = result["both_runs"][k]["mean"]
        parts = (result["summary"][k]["mean"], result["first_run"][k]["mean"])
        assert both == pytest.approx(np.mean(parts))
    assert set(result["answers"]) == set(repeat_answers())
    seeds = {run_amount.seed_of(c, p, u) for c in (cfg, again) for p in range(2)
             for u in ("train", "looks", "measure")}  # fmt: skip
    assert len(seeds) == 12
