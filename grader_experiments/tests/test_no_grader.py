import json
import pickle

import pytest
import yaml
from gradelab import late_grading, no_grader, real_results, run_amount, who_finishes
from test_amount import finished  # noqa: F401, a small finished run


def between(low, high):
    return dict(mean=(low + high) / 2, low=low, high=high)


def test_the_rules():
    def answer(low, high):
        x = dict(large=between(low, high), small=between(low, high),
                 alone=between(low, high))  # fmt: skip
        got = no_grader.judge(x, 0.5)
        assert got["large"] == got["small"]
        return got["large"], got["alone_helps"]

    assert answer(0.1, 0.4) == ("the grader adds", "yes")
    assert answer(-2, -0.1) == ("better without", "no")
    assert answer(-0.4, 0.4) == ("about the same", "undecided")
    assert answer(-0.4, 0.6) == ("undecided", "undecided")


def test_from_finished_trainings_to_the_report(finished, tmp_path):  # noqa: F811
    tmp, source = finished
    trained = str(tmp / "out" / "player_{player}" / "trained")
    cfg = dict(
        out=str(tmp_path / "alone"), source=str(tmp / "amount.yaml"), players=[0, 1],
        real_cut=14, updates=6, eval_every=2, looks=[2, 6], small=2, large=6, margin=0.5,
        with_grader={k: f"{trained}/{run_amount.label('a', n)}.pkl" for k, n in dict(
            real_65536=8, real_262144=16, late_first=32, late_repeat=32).items()},
        measure=dict(eval_games=32, eval_batch=16, eval_replays=1),
    )  # fmt: skip
    for p in cfg["players"]:
        no_grader.one_player(cfg, p)
    result = no_grader.report(cfg)
    here = tmp_path / "alone"
    saved = pickle.loads((here / "player_0" / "score.pkl").read_bytes())
    # every game is paid its real result and nothing else is new in the training
    old = pickle.loads((tmp / "out/player_0/trained/position+a8.pkl").read_bytes())
    wanted = {**old["settings"], "real_games": 8, "real_cut": 14, "eval_every": 2}
    assert saved["settings"] == wanted and saved["done"] == 6
    own = {k: [json.loads((here / f"player_{p}.json").read_text())["rises"][k]["mean"]["own"]
               for p in cfg["players"]] for k in result["tables"]}  # fmt: skip
    assert own["alone_2"] != own["alone_6"]
    want = 100 * (sum(own["late_first"]) - sum(own["alone_6"])) / 2
    assert result["asked"]["large"]["mean"] == pytest.approx(want)
    want = 100 * (
        (sum(own["real_65536"]) + sum(own["real_262144"])) / 2 - sum(own["alone_2"])
    )
    assert result["asked"]["small"]["mean"] == pytest.approx(want / 2)


def test_the_config():
    cfg = yaml.safe_load(open("configs/no_grader_catan.yaml"))
    late = yaml.safe_load(open("configs/late_grading_catan.yaml"))
    real = yaml.safe_load(open("configs/real_results_catan.yaml"))
    source = yaml.safe_load(open(cfg["source"]))
    _, x_cfg, _ = run_amount.settings(source)
    assert cfg["real_cut"] == real["real_cut"] == late["cut"][1]
    assert {cfg["small"], cfg["large"]} <= set(cfg["looks"])
    assert not any(n % cfg["eval_every"] for n in (*cfg["looks"], cfg["updates"]))
    # as many finished games in all: about 21% and 22% of the trainings with a grader
    games = x_cfg["games"] * x_cfg["updates"]
    small, large = (x_cfg["games"] * cfg[k] for k in ("small", "large"))
    assert 65536 + 0.22 * games < small < 262144 + 0.22 * games
    assert large == pytest.approx(4194304 + 0.21 * games, rel=0.02)
    used, seeds = set(), []
    for run_ in late["runs"].values():
        source = yaml.safe_load(open(run_["config"]))
        for p in cfg["players"]:
            used |= {real_results.seed_of(p, u) for u in real_results.USES}
            used.add(who_finishes.seed_of(source, p))
            used |= {late_grading.seed_of(source, p, u) for u in late_grading.USES}
            used |= {
                run_amount.seed_of(source, p, u) for u in ("train", "looks", "measure")
            }
    for p in cfg["players"]:
        seeds += [no_grader.seed_of(p, u) for u in no_grader.USES]
    assert len(set(seeds)) == 10 and not used & set(seeds)
