import json
import pickle

import numpy as np
import pytest
import yaml
from gradelab import late_grading, run_amount, who_finishes
from test_amount import finished  # noqa: F401, a small finished run


def between(low, high):
    return dict(mean=(low + high) / 2, low=low, high=high)


def test_the_rules():
    below, above, open_ = (-2, -1), (1, 2), (-1, 1)

    def answers(old, half, own=open_, largest=open_):
        return late_grading.judge(
            dict(new_minus_old=between(*old), new_minus_half=between(*half),
                 own_new_minus_old=between(*own), own_largest=between(*largest))
        )  # fmt: skip

    assert answers(below, below)["second_loss"] == "mostly gone"
    assert answers(below, open_)["second_loss"] == "smaller"
    assert answers(below, above)["second_loss"] == "smaller"
    assert answers(open_, open_)["second_loss"] == "undecided"
    assert answers(above, above)["second_loss"] == "not smaller"
    got = answers(below, below, above, below)
    assert (got["better_itself"], got["wins_more_itself"]) == ("yes", "no")


def test_from_a_finished_run_to_the_report(finished, tmp_path):  # noqa: F811
    tmp, source = finished
    path = str(tmp / "amount.yaml")
    cfg = dict(
        out=str(tmp_path), players=[0, 1], cut=[4, 14], eval_every=2, largest=32,
        runs=dict(first=dict(config=path, sizes=[8, 16, 32]),
                  repeat=dict(config=path, sizes=[32])),
        measure=dict(eval_games=32, eval_batch=16, eval_replays=1), main_sizes=[8, 16],
    )  # fmt: skip
    for p in range(2):
        late_grading.one_player(cfg, p)
    result = late_grading.report(cfg)
    saved = json.loads((tmp_path / "first" / "player_0.json").read_text())
    assert set(saved["old"]) == set(saved["new"]) == {"8", "16", "32"}
    assert saved["old"]["8"]["mean"] != saved["new"]["8"]["mean"]
    assert not any(saved["control"][0]["mean"].values())  # the base player itself
    asked, tables = result["asked"], result["tables"]
    want = np.mean([tables[f"first new {n}"]["own"]["mean"]
                    - tables[f"first old {n}"]["own"]["mean"] for n in (8, 16)])  # fmt: skip
    assert asked["own_new_minus_old"]["mean"] == pytest.approx(want)
    want = np.mean([tables[f"{r} new 32"]["own"]["mean"] for r in cfg["runs"]])
    assert asked["own_largest"]["mean"] == pytest.approx(want)
    # only the graded moments are new in the training, apart from how often it saves
    name = run_amount.label("a", 8)
    new = tmp_path / "first" / "player_0" / "trained" / f"{name}.pkl"
    old = tmp / "out" / "player_0" / "trained" / f"{name}.pkl"
    new, old = (pickle.loads(f.read_bytes()) for f in (new, old))
    differ = {k for k in new["settings"] if new["settings"][k] != old["settings"][k]}
    assert differ == {"cut", "eval_every"} and new["done"] == old["done"]


def test_the_config():
    cfg = yaml.safe_load(open("configs/late_grading_catan.yaml"))
    assert set(cfg["main_sizes"]) < set(cfg["runs"]["first"]["sizes"])
    seeds, used = [], set()
    for mine in cfg["runs"].values():
        source = yaml.safe_load(open(mine["config"]))
        many, x_cfg, _ = run_amount.settings(source)
        assert cfg["largest"] in mine["sizes"] and set(mine["sizes"]) <= set(
            many["sizes"]
        )
        assert x_cfg["cut"] == [40, 160] and cfg["cut"] == [40, 240]
        assert x_cfg["updates"] % cfg["eval_every"] == 0
        for p in cfg["players"]:
            seeds += [late_grading.seed_of(source, p, u) for u in ("train", "measure")]
            used.add(who_finishes.seed_of(source, p))
            used |= {
                run_amount.seed_of(source, p, u) for u in ("train", "looks", "measure")
            }
    assert len(set(seeds)) == 20 and not used & set(seeds)
