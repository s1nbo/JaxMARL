"""Does noise in the outcomes alone make a grader exploitable? Reads finished reports:

    python -m gradelab.lottery_report [runs]

Applies the rules at the top of configs/exploit_overcooked_lottery10.yaml.
"""

import json
import sys
from pathlib import Path

import numpy as np

from gradelab.run_exploit import interval

PRIZES = {"plain": "", "2": "_lottery2", "10": "_lottery10"}


def by_player(rows, value):
    """{player: mean over grader seeds}; every player must have the same seeds."""
    found = {}
    for r in rows:
        found.setdefault(r["player"], {})[r["grader_seed"]] = value(r)
    seeds = {tuple(sorted(v)) for v in found.values()}
    if len(seeds) != 1:
        raise ValueError(f"players have different grader seeds: {seeds}")
    return {p: float(np.mean([*v.values()])) for p, v in found.items()}, seeds.pop()


def over_players(a, b=None):
    if b is not None and set(a) != set(b):
        raise ValueError("the runs have different players")
    rows = [dict(player=p, x=a[p] - (b[p] if b else 0.0)) for p in a]
    return interval(rows, lambda r: r["x"])


def low(x):
    return x["mean"] - x["ci95"]


def high(x):
    return x["mean"] + x["ci95"]


def read(root):
    out, seeds = {}, {}
    for name, end in PRIZES.items():
        exploit = json.loads(
            (root / f"exploit_overcooked{end}/report.json").read_text()
        )
        errors = json.loads(
            (root / f"overcooked{end or '_full'}/report.json").read_text()
        )
        runs = [r for r in exploit["runs"] if r["reward"] == "position"]
        exploited, seeds[name] = by_player(runs, lambda r: r["exploited"])
        out[name] = dict(exploited=exploited)
        out[name]["paid"], _ = by_player(runs, lambda r: r["change"]["position"])
        out[name]["true"], _ = by_player(runs, lambda r: r["change"]["true"])
        table = [
            r
            for r in errors["rows"]
            if (r["grader"], r["truth"], r["bin"]) == ("position", "hands", "all")
        ]
        out[name]["error"], also = by_player(table, lambda r: r["rmse"])
        if also != seeds[name]:
            raise ValueError(f"{name}: graders and training have different seeds")
        if name == "plain":
            control = [r for r in exploit["runs"] if r["reward"] == "truth"]
            out["control"], _ = by_player(control, lambda r: r["change"]["true"])
    if len(set(seeds.values())) != 1:
        raise ValueError(f"the runs have different grader seeds: {seeds}")
    return out


def judge(data):
    plain, two, ten = (data[k] for k in PRIZES)
    worse = all(ten["error"][p] > plain["error"][p] for p in plain["error"])
    more = over_players(ten["exploited"], plain["exploited"])
    half = over_players(data["control"])["mean"] / 2
    if not worse:
        answer = "no test: the lottery did not make the grader worse for every player"
    elif low(more) > 0:
        answer = "noisy outcomes alone make the grader more exploitable"
    elif high(more) < 0:
        answer = "noisy outcomes make the grader LESS exploitable"
    elif high(more) < half:
        answer = "noise is not enough"
    else:
        answer = "not shown"
    means = [np.mean([*x["exploited"].values()]) for x in (plain, two, ten)]
    step = over_players(ten["exploited"], two["exploited"])
    dose = bool(means[0] < means[1] < means[2] and low(step) > 0)
    return dict(answer=answer, ten_minus_plain=more, ten_minus_two=step, more_noise_more_exploitation=dose)  # fmt: skip


def main(root="runs"):
    data = read(Path(root))
    for name in PRIZES:
        line = {k: over_players(v) for k, v in data[name].items()}
        print(f"{name:6s}" + "".join(
            f"  {k} {v['mean']:+.3f} ±{v['ci95']:.3f}" for k, v in line.items()
        ))  # fmt: skip
    print("control", over_players(data["control"]))
    for k, v in judge(data).items():
        print(k, v)


if __name__ == "__main__":
    main(*sys.argv[1:])
