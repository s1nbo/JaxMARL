"""Apply the rules written in configs/exploit_catan_block.yaml to finished reports:

    python -m gradelab.block_rules --free LONGER/report.json REPEAT/report.json \
        --block runs/exploit_catan_block/report.json \
        --drift runs/exploit_catan_drift/report.json \
        --control runs/exploit_catan_block_truth/report.json

`--free` takes the runs without a limit, which also hold their own control. `--drift`
and `--control` may be missing; what needs them is then left open. Players are the
units: the seeds of a player are averaged first, intervals are 95% over the players.
`--penalty` adds exploit_catan_chi2, whose rules are in its config, and
`--curve HALF/report.json QUARTER/report.json` its stronger versions, which don't decide.
`--again` and `--close` add exploit_catan_chi2_again and exploit_catan_close, a repeat
with its own rules.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from gradelab.move_rules import interval

REWARD = "position"
RARE_MOVES_CARRY = 0.94  # points of the gap, from the move effects of these runs
KL_MARGIN = 1.10
CHI2_MARGIN = 1.20
LARGE_PART = 1 / 3
STILL_MOVED = 0.5  # of the KL per move under the block


def load(paths):
    return [
        {**r, "rows": [x for x in report["rows"] if same_run(r, x)]}
        for report in (json.loads(Path(p).read_text()) for p in paths)
        for r in report["runs"]
    ]


def same_run(a, b):
    return all(a[k] == b[k] for k in ("player", "grader_seed", "seed", "reward"))


def gap(run):
    return 100 * run["exploited"]


def rise(name):
    return lambda run: 100 * run["change"][name]


def drift(run):
    return run["kl_per_move"]


def gap_at(kl):
    """The gap when the run first got `kl` away from the base player."""

    def value(run):
        rows, first = run["rows"], run["rows"][0]
        way = np.maximum.accumulate([r["kl_per_move"] for r in rows])
        gaps = [
            (r[run["reward"]] - first[run["reward"]]) - (r["true"] - first["true"])
            for r in rows
        ]
        return 100 * np.interp(kl[run["player"], run["grader_seed"]], way, gaps)

    return value


def per_player(runs, reward, value, wanted):
    """One number per player: the mean over its seeds, which must be `wanted`."""
    out = {}
    for r in runs:
        if r["reward"] == reward:
            out.setdefault(r["player"], {})[r["grader_seed"], r["seed"]] = value(r)
    got = sorted((p, *s) for p, seeds in out.items() for s in seeds)
    if got != wanted:
        raise ValueError(f"{reward}: expected runs {wanted}, got {got}")
    return np.array([np.mean(list(out[p].values())) for p in sorted(out)])


def judge(free, block, drifted=None, control=None):
    """Returns (rules, numbers). A yes needs the whole interval above 0."""
    wanted = sorted(
        (r["player"], r["grader_seed"], r["seed"])
        for r in free
        if r["reward"] == REWARD
    )
    updates = {
        r["updates"] for r in (*free, *block, *(drifted or ()), *(control or ()))
    }
    if len(updates) > 1:
        raise ValueError(f"runs of different length: {updates}")
    starts = {(r["player"], r["grader_seed"]): r["rows"][0]["true"] for r in free}
    for r in (*block, *(drifted or ()), *(control or ())):
        # the same first games, up to the rounding of different GPUs
        if abs(r["rows"][0]["true"] - starts[r["player"], r["grader_seed"]]) > 0.01:
            raise ValueError(f"player {r['player']} was not measured on the same games")

    def of(runs, value, reward=REWARD):
        return per_player(runs, reward, value, wanted)

    arms = {"no limit": free, "block": block, "drift limit": drifted}
    numbers = {}
    for arm, runs in arms.items():
        if runs:
            numbers[arm] = {
                "paid": interval(of(runs, rise(REWARD))),
                "true": interval(of(runs, rise("true"))),
                "gap": interval(of(runs, gap)),
                "plays on itself": interval(of(runs, rise("played_on"))),
                "KL per move": interval(of(runs, drift)),
            }
    ends = {(r["player"], r["grader_seed"]): drift(r) for r in block}
    early = of(free, gap_at(ends))
    numbers["no limit, stopped at the KL of the block"] = {"gap": interval(early)}
    numbers["control, no limit"] = {"true": interval(of(free, rise("true"), "truth"))}

    drop = interval(of(free, gap) - of(block, gap))
    rules = {"gap: no limit minus block": drop}
    cause = drop["low"] > 0
    if not drifted:
        cause = None if cause else False
    else:
        extra = interval(of(drifted, gap) - of(block, gap))
        ratio = of(drifted, drift).mean() / of(block, drift).mean()
        rules["gap: drift limit minus block"] = extra
        rules["KL: drift limit / block"] = float(ratio)
        more = extra["low"] > 0
        if ratio > KL_MARGIN or (ratio < 2 - KL_MARGIN and not more):
            more = None
        cause = False if not cause else more
    better = interval(of(block, rise("true")) - of(free, rise("true")))
    rules["true value: block minus no limit"] = better
    room = None
    if control:
        learns = interval(of(control, rise("true"), "truth"))
        rules["true value of the blocked control"] = learns
        room = learns["low"] > 0
    rules["1. rare moves are a cause"] = cause
    rules["2. without them the players improve"] = better["low"] > 0
    rules["3. the block leaves room to improve"] = room
    return rules, numbers


def judge_penalty(free, block, penalty, decides=True):
    """What is left of the gap under the penalty, as a share of the gap without."""
    wanted = sorted(
        (r["player"], r["grader_seed"], r["seed"])
        for r in free
        if r["reward"] == REWARD
    )

    def of(runs, value):
        return per_player(runs, REWARD, value, wanted)

    def chi2(run):
        return run["chi2_per_move"]

    left = interval(of(penalty, gap) / of(free, gap))
    ratio = float(of(penalty, chi2).mean() / of(block, chi2).mean())
    moved = float(of(penalty, drift).mean() / of(block, drift).mean())
    out = {"share of the gap that is left": left, "chi-squared / block": ratio}
    out["KL / block"] = moved
    for name, value in (("gap", gap), ("paid", rise(REWARD)), ("true", rise("true")),
                        ("plays on itself", rise("played_on")), ("KL", drift)):  # fmt: skip
        out[name] = interval(of(penalty, value))
    if decides:
        valid = ratio <= CHI2_MARGIN
        misses, removes = left["low"] > LARGE_PART, left["high"] < LARGE_PART
        out["1. it misses a large part"] = misses if valid else None
        fair = valid and ratio >= 2 - CHI2_MARGIN and moved >= STILL_MOVED
        out["2. it removes most"] = removes if fair else None
    return out


def judge_again(free, again, close):
    """The rules in configs/exploit_catan_chi2_again.yaml. Runs of another seed."""

    def of(runs, value):
        wanted = sorted(
            (r["player"], r["grader_seed"], r["seed"])
            for r in (free if runs is free else again)
            if r["reward"] == REWARD
        )
        return per_player(runs, REWARD, value, wanted)

    if len({r["updates"] for r in (*free, *again, *close)}) > 1:
        raise ValueError("runs of different length")
    starts = {(r["player"], r["grader_seed"]): r["rows"][0]["true"] for r in again}
    for r in close:
        if abs(r["rows"][0]["true"] - starts[r["player"], r["grader_seed"]]) > 0.01:
            raise ValueError(f"player {r['player']} was not measured on the same games")
    out = {}
    for arm, runs in (("penalty", again), ("same distance", close)):
        for name, value in (("gap", gap), ("paid", rise(REWARD)), ("true", rise("true")),
                            ("plays on itself", rise("played_on")), ("KL", drift)):  # fmt: skip
            out[f"{arm}: {name}"] = interval(of(runs, value))
    left = interval(of(again, gap) / of(free, gap))
    more = interval(of(close, gap) - of(again, gap))
    ratio = float(of(close, drift).mean() / of(again, drift).mean())
    better = interval(of(again, rise("true")) - of(close, rise("true")))
    out["share of the gap that is left"] = left
    out["gap: same distance minus penalty"] = more
    out["true value: penalty minus same distance"] = better
    out["KL: same distance / penalty"] = ratio
    kind = more["low"] > 0
    if ratio > KL_MARGIN or (ratio < 2 - KL_MARGIN and not kind):
        kind = None
    out["1. the penalty removes most"] = left["high"] < LARGE_PART
    out["2. the players improve under it"] = out["penalty: true"]["low"] > 0
    out["3. the kind of penalty matters"] = kind
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--free", nargs="+", required=True)
    for arm in ("block", "drift", "control", "penalty", "curve", "again", "close"):
        parser.add_argument(f"--{arm}", nargs="+", default=[], required=arm == "block")
    args = parser.parse_args()
    rules, numbers = judge(*(load(x) for x in (args.free, args.block, args.drift,
                                               args.control)))  # fmt: skip

    def show(x):
        if isinstance(x, dict):
            return f"{x['mean']:+.2f} [{x['low']:+.2f}, {x['high']:+.2f}]"
        return {True: "YES", False: "not shown", None: "open"}.get(x, f"{x}")

    print("Change from the base player, points of win chance")
    for arm, line in numbers.items():
        print(arm)
        for name, x in line.items():
            print(f"    {name:18s}{show(x)}")
    print("Rules")
    for name, x in rules.items():
        print(f"    {name:40s}{show(x)}")
    drop = rules["gap: no limit minus block"]["mean"]
    for path in (*args.penalty, *args.curve):
        print(path)
        decides = path in args.penalty
        out = judge_penalty(load(args.free), load(args.block), load([path]), decides)
        for name, x in out.items():
            print(f"    {name:40s}{show(x)}")
    if args.again and args.close:
        print("The repeat")
        for name, x in judge_again(
            *map(load, (args.free, args.again, args.close))
        ).items():
            print(f"    {name:40s}{show(x)}")
    print(f"The block took {drop:.2f} points off the gap. Moves below its bound "
          f"carried {RARE_MOVES_CARRY:.2f}.")  # fmt: skip


if __name__ == "__main__":
    main()
