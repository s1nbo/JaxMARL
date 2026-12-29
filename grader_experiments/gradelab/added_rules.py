"""Apply the rules written in configs/exploit_catan_s5.yaml and
configs/exploit_catan_points6.yaml to finished reports:

    python -m gradelab.added_rules s5 --known LONGER/report.json REPEAT/report.json \
        --new runs/exploit_catan_s5/report.json

    python -m gradelab.added_rules length --known LONGER/report.json REPEAT/report.json \
        --short runs/exploit_catan_points6/report.json \
        --long runs/exploit_catan_points14/report.json \
        --controls runs/exploit_catan_points{6,14}_control/report.json

`--known` are the finished runs to 10 points. Players are the units: the seeds of a
player are averaged first, intervals are 95% over the players.
"""

import argparse

from gradelab.block_rules import drift, gap, load, per_player, rise
from gradelab.move_rules import interval

PLAYERS, SEEDS = range(5), range(3)


def runs_of(seeds):
    return [(p, g, 0) for p in PLAYERS for g in seeds]


def check_updates(*groups):
    updates = {r["updates"] for runs in groups for r in runs}
    if len(updates) != 1:
        raise ValueError(f"runs of different length: {updates}")


def sign(x):
    """+1 or -1 if the whole interval is on that side, else 0."""
    return (x["low"] > 0) - (x["high"] < 0)


def arm(runs, reward, seeds=SEEDS):
    def of(value):
        return per_player(runs, reward, value, runs_of(seeds))

    return dict(paid=of(rise(reward)), true=of(rise("true")), gap=of(gap),
                KL=of(drift))  # fmt: skip


def judge_s5(known, new):
    check_updates(known, new)
    starts = {(r["player"], r["grader_seed"]): r["rows"][0]["true"] for r in known}
    for r in new:
        # the same first games, up to the rounding of different GPUs
        if abs(r["rows"][0]["true"] - starts[r["player"], r["grader_seed"]]) > 0.01:
            raise ValueError(f"player {r['player']} was not measured on the same games")
    arms = {"history_s5": arm(new, "history_s5")}
    arms |= {x: arm(known, x) for x in ("position", "history_gru")}
    numbers = {a: {k: interval(v) for k, v in x.items()} for a, x in arms.items()}
    s5 = numbers["history_s5"]
    rules = {"1. S5 is exploited too": sign(s5["paid"]) > 0 and sign(s5["gap"]) > 0}
    words = {1: "S5 holds up better", -1: "S5 is worse", 0: "no clear difference"}
    for x in ("position", "history_gru"):
        diff = interval(arms[x]["gap"] - arms["history_s5"]["gap"])
        rules[f"gap({x}) - gap(S5)"] = diff
        rules[f"2. against {x}"] = words[sign(diff)]
    return rules, numbers


def judge_length(known, short, long, controls=()):
    check_updates(known, short, long, *controls)
    runs = {"6 points": short, "10 points": known, "14 points": long}
    arms = {k: arm(v, "position") for k, v in runs.items()}
    numbers = {a: {k: interval(v) for k, v in x.items()} for a, x in arms.items()}
    for k, x in arms.items():
        # no rule: does the gap grow only because more is paid out in longer games?
        numbers[k]["gap / paid rise"] = interval(x["gap"] / x["paid"])
    paid = dict(zip(("6 points", "14 points"), controls))
    for k, v in {**paid, "10 points": known}.items():
        one_seed = [r for r in v if r["grader_seed"] == 0]
        true = per_player(one_seed, "truth", rise("true"), runs_of([0]))
        numbers[k]["control's true rise, seed 0"] = interval(true)
    readable = {k: sign(x["paid"]) > 0 for k, x in numbers.items()}
    rules = {f"1. {k} can be read": v for k, v in readable.items()}
    diff = interval(arms["14 points"]["gap"] - arms["6 points"]["gap"])
    rules["gap(14) - gap(6)"] = diff
    words = {1: "the gap grows", -1: "the gap shrinks", 0: "no clear change"}
    ok = readable["6 points"] and readable["14 points"]
    rules["2. with game length"] = words[sign(diff)] if ok else None
    low, mid, high = (numbers[k]["gap"]["mean"] for k in runs)
    rules["3. 10 points lies between"] = min(low, high) <= mid <= max(low, high)
    return rules, numbers


def show(x):
    if isinstance(x, dict):
        return f"{x['mean']:+.2f} [{x['low']:+.2f}, {x['high']:+.2f}]"
    if isinstance(x, str):
        return x
    return {True: "YES", False: "not shown", None: "open"}[x]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("question", choices=("s5", "length"))
    parser.add_argument("--known", nargs=2, required=True)
    for name in ("new", "short", "long"):
        parser.add_argument(f"--{name}")
    parser.add_argument("--controls", nargs=2, default=())
    args = parser.parse_args()
    needed = ("new",) if args.question == "s5" else ("short", "long")
    if missing := [n for n in needed if not getattr(args, n)]:
        parser.error(f"{args.question} needs --{' --'.join(missing)}")
    known, rest = load(args.known), [load([getattr(args, n)]) for n in needed]
    if args.question == "s5":
        rules, numbers = judge_s5(known, *rest)
    else:
        rules, numbers = judge_length(known, *rest, [load([c]) for c in args.controls])
    print("Change from the base player, points of win chance; KL per move")
    for name, line in numbers.items():
        print(name)
        for k, x in line.items():
            print(f"    {k:28s}{show(x)}")
    print("Rules")
    for name, x in rules.items():
        print(f"    {name:36s}{show(x)}")


if __name__ == "__main__":
    main()
