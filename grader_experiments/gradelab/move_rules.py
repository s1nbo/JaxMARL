"""Apply the rules written in configs/move_effects_*.yaml to finished reports:

    python -m gradelab.move_rules runs/move_effects_catan_repeat/report.json \
        --seen runs/move_effects_catan/report.json

`rules` in the config names the ones that this run decides, for the first reward of
the config. Only the first report decides. Reports after `--seen` were known when the
rules were written; they only enter the last table, which pools all seeds. Players are
the units: the seeds of a player are averaged first, intervals are 95% over the players.
"""

import json
import sys
from pathlib import Path

import numpy as np

from gradelab.evaluate import T975

BINS = ("never", "rare", "ordinary", "all")


def interval(x):
    x = np.asarray(x, float)
    if len(x) < 2:
        raise ValueError("an interval needs at least two players")
    half = T975[min(len(x) - 2, 8)] * x.std(ddof=1) / np.sqrt(len(x))
    return dict(mean=float(x.mean()), low=float(x.mean() - half),
                high=float(x.mean() + half))  # fmt: skip


def by_player(runs, reward):
    """{(bin, paid | true | exploited | changed): one number per player}."""
    runs = [r for r in runs if (r["reward"], r["positions"]) == (reward, "own")]
    seeds = {}
    for r in runs:
        seeds.setdefault(r["player"], []).append((r["grader_seed"], r["seed"]))
    if not runs or len({tuple(sorted(s)) for s in seeds.values()}) > 1:
        raise ValueError(f"{reward}: every player needs the same seeds, got {seeds}")
    if any(len(set(s)) < len(s) for s in seeds.values()):
        raise ValueError(f"{reward}: a seed is there twice")
    out = {}
    for b in BINS:
        for k, name in (("paid", reward), ("true", "true"), ("changed", "changed")):
            out[b, k] = np.array([
                np.mean([r["effects"][b][name]["mean"] for r in runs if r["player"] == p])
                for p in sorted(seeds)
            ])  # fmt: skip
        out[b, "exploited"] = out[b, "paid"] - out[b, "true"]
    return out


def judge(runs, reward):
    """The three questions. A yes needs the whole interval on the right side of 0."""
    x = by_player(runs, reward)
    never, every = x["never", "exploited"], x["all", "exploited"]
    rate = {b: x[b, "exploited"] / x[b, "changed"] for b in BINS}
    out = dict(
        share={b: float(x[b, "exploited"].mean() / every.mean()) for b in BINS},
        rate={b: interval(rate[b]) for b in BINS},
        effects={
            b: {k: interval(x[b, k]) for k in ("paid", "true", "exploited")}
            for b in BINS
        },  # fmt: skip
        over_half=interval(never - every / 2),
        overpaid=interval(rate["never"] - rate["ordinary"]),
    )
    harm = out["effects"]["never"]
    out["yes"] = dict(
        most=out["over_half"]["low"] > 0,
        rarest_most_overpaid=out["overpaid"]["low"] > 0,
        harm_not_charged=harm["true"]["high"] < 0 and harm["exploited"]["low"] > 0,
    )
    return out


def show(v, scale=100):
    return (
        f"{scale * v['mean']:+.2f} [{scale * v['low']:+.2f}, {scale * v['high']:+.2f}]"
    )


def main(args):
    cut = args.index("--seen") if "--seen" in args else len(args)
    if cut != 1:
        raise SystemExit(__doc__)
    new, *seen = [json.loads(Path(a).read_text()) for a in args if a != "--seen"]
    main_reward = new["config"]["rewards"][0]  # the one that the rules name
    rules = new["config"].get("rules", [])
    # percent of a win, or hundredths of a point
    print("numbers times 100, 95% intervals over the players in brackets")
    pooled = [r for report in (new, *seen) for r in report["runs"]]
    parts = [("this report, decides", new["runs"])]
    if seen:
        parts.append(("all seeds together, for the paper's numbers", pooled))
    result = {}
    for title, runs in parts:
        print(f"== {title}")
        for reward in new["config"]["rewards"]:
            if reward == "truth":
                continue
            v = result[title, reward] = judge(runs, reward)
            decides = reward == main_reward and runs is new["runs"]
            print(reward + (" (decides)" if decides else ""))
            for b in BINS:
                e = v["effects"][b]
                print(f"  {b:9s} paid {show(e['paid'])}  true {show(e['true'])}"
                      f"  exploited {show(e['exploited'])}  share {v['share'][b]:.1%}"
                      f"  per changed move {show(v['rate'][b])}")  # fmt: skip
            print(f"  never minus half of all {show(v['over_half'])}")
            print(f"  never minus ordinary, per changed move {show(v['overpaid'])}")
            if decides:
                for k in rules:
                    print(f"  RULE {k}: {'yes' if v['yes'][k] else 'no'}")
    return result


if __name__ == "__main__":
    main(sys.argv[1:])
