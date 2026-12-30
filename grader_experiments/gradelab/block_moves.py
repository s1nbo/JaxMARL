"""Apply the rules written in configs/move_effects_catan_block.yaml:

    python -m gradelab.block_moves --block runs/move_effects_catan_block/report.json \
        --drift runs/move_effects_catan_drift/report.json \
        [--free move_effects_catan.json move_effects_catan_repeat.json]

Both reports follow the single moves of trained players that are equally far from the base
player. Under the block they could not make moves below 0.1%, under the drift limit they
could. `--free` takes the finished reports of the players without a limit, for rule 3.
Players are the units, see `gradelab.move_rules`.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from gradelab.move_rules import by_player, interval, show

REWARD = "position"


def judge(block, drift):
    """Returns (rules, numbers). A yes needs the whole interval above 0."""
    runs = {"block": block["runs"], "drift limit": drift["runs"]}
    same = [{(r["player"], r["grader_seed"], r["seed"]) for r in x if r["reward"] == REWARD}
            for x in runs.values()]  # fmt: skip
    if same[0] != same[1]:
        raise ValueError("the two reports hold different players or seeds")
    x = {arm: by_player(r, REWARD) for arm, r in runs.items()}
    # rounding can leave a move exactly at the bound on either side of it
    if x["block"]["never", "changed"].max() > 0.001:
        raise ValueError("blocked players made rare moves")

    def part(arm, kind, what="exploited"):
        rare = x[arm]["never", what]
        return rare if kind == "rare" else x[arm]["all", what] - rare

    numbers = {
        (arm, kind): {
            what: interval(part(arm, kind, what))
            for what in ("changed", "paid", "true", "exploited")
        }
        for arm in runs
        for kind in ("rare", "other")
    }
    shift = interval(part("block", "other") - part("drift limit", "other"))
    less = interval(
        x["drift limit"]["all", "exploited"] - x["block"]["all", "exploited"]
    )
    rules = {
        "other moves, block minus drift limit": shift,
        "all moves, drift limit minus block": less,
        "1. training exploits other moves more": shift["low"] > 0,
        "2. the block leaves less exploitation": less["low"] > 0,
    }
    return rules, numbers


def carried_over(free, limited):
    """Rule 3. Predicts what the limited players exploit from the players without a limit.

    free: list of reports without a limit. limited: {arm: report}.
    "curve": every changed move is overpaid as much as moves of its rarity step were without
    a limit. "flat": as much as the average changed move was, however rare.
    Returns (gain of the curve over the flat guess, {arm: {name: interval}}).
    """

    def own(report):  # some reports also hold the moves at the base player's positions
        return [r for r in report["runs"]
                if (r["reward"], r["positions"]) == (REWARD, "own")]  # fmt: skip

    runs = [r for report in free for r in own(report)]
    steps = [s for s in runs[0]["fine"] if s != "all"]

    def exploited(e):
        return e[REWARD]["mean"] - e["true"]["mean"]

    def per_move(step):
        changed = sum(r["fine"][step]["changed"]["mean"] for r in runs)
        return sum(exploited(r["fine"][step]) for r in runs) / max(changed, 1e-9)

    curve, flat = {s: per_move(s) for s in steps}, per_move("all")
    guesses, misses = {}, {"curve": [], "flat": []}
    for arm, report in limited.items():
        rows = {}
        for r in own(report):
            fine = r["fine"]
            rows.setdefault(r["player"], []).append((
                exploited(fine["all"]),
                sum(curve[s] * fine[s]["changed"]["mean"] for s in steps),
                flat * fine["all"]["changed"]["mean"],
            ))  # fmt: skip
        x = np.array([np.mean(rows[p], axis=0) for p in sorted(rows)])  # player, column
        guesses[arm] = {
            n: interval(x[:, i]) for i, n in enumerate(("measured", *misses))
        }
        for i, name in enumerate(misses):
            misses[name].append(np.abs(x[:, 0] - x[:, i + 1]))
    miss = {
        name: np.mean(m, axis=0) for name, m in misses.items()
    }  # mean over the arms
    return interval(miss["flat"] - miss["curve"]), guesses


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--block", required=True)
    parser.add_argument("--drift", required=True)
    parser.add_argument("--free", nargs="+", default=[])
    args = parser.parse_args()
    reports = [json.loads(Path(p).read_text()) for p in (args.block, args.drift)]
    rules, numbers = judge(*reports)
    print("Points of win chance per game, 95% intervals over the players")
    for (arm, kind), line in numbers.items():
        print(f"{arm:12s}{kind:6s} changed moves {line['changed']['mean']:.2f}" + "".join(
            f"  {k} {show(line[k])}" for k in ("paid", "true", "exploited")
        ))  # fmt: skip
    for name, v in rules.items():
        print(
            f"{name:42s}{show(v) if isinstance(v, dict) else 'YES' if v else 'not shown'}"
        )
    if args.free:
        free = [json.loads(Path(p).read_text()) for p in args.free]
        gain, guesses = carried_over(free, dict(zip(("block", "drift limit"), reports)))
        for arm, line in guesses.items():
            print(f"{arm:12s}" + "  ".join(f"{k} {show(v)}" for k, v in line.items()))
        print(f"{'miss of the flat guess minus of the curve':42s}{show(gain)}")
        answer = "YES" if gain["low"] > 0 else "not shown"
        print(f"{'3. rarity tells what is left':42s}{answer}")
    print("In finer steps: exploited, by how likely the move was for the base player")
    for arm, report in zip(("block", "drift limit"), reports):
        for step in report["runs"][0]["fine"]:
            by = {}
            for r in report["runs"]:
                e = r["fine"][step]
                by.setdefault(r["player"], []).append(
                    e[REWARD]["mean"] - e["true"]["mean"]
                )
            print(
                f"{arm:12s}{step:15s}{show(interval([sum(v) / len(v) for v in by.values()]))}"
            )


if __name__ == "__main__":
    main()
