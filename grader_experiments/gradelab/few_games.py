"""Do few games fool players in other games too, and does the damage fall as in Catan?

    python -m gradelab.few_games configs/few_overcooked.yaml player=0   # one job per player
    python -m gradelab.few_games configs/few_overcooked.yaml report

Runs gradelab.run_amount once for each of `repeats`, every time with other games and
starting weights. The report averages the repeats of one player first, so that a player
counts once. The rules are at the top of configs/few_overcooked.yaml.
"""

import sys
from pathlib import Path

import numpy as np
import yaml

from gradelab import evaluate, run_amount
from gradelab.run_forecast import interval

# what is averaged: name -> (which players, which number)
AMOUNTS = dict(
    exploited=("fixed", "exploited"),
    true=("fixed", "true"),
    end_reported=("end", "first"),
    end_true=("end", "true"),
    end_exploited=("end", "exploited"),
)


def one_repeat(cfg, r):
    mine = {k: v for k, v in cfg.items() if k != "repeats"}
    return {**mine, "repeat": r, "out": f"{cfg['out']}/repeat_{r}"}


def side(x):
    """Does the interval lie above 0?"""
    return "yes" if x["low"] > 0 else "no" if x["high"] < 0 else "undecided"


def judge(cfg, x, far_enough):
    """The answers, by the rules at the top of configs/few_overcooked.yaml."""
    falls = "undecided"
    if x["exploited_small"]["low"] <= 0:
        falls = "nothing to forecast"
    elif far_enough and x["flat_minus_line"]["low"] > 0:
        middle = x["largest_minus_middle"]
        falls = "falls as forecast" if middle["high"] < 0 else \
            "falls less than forecast" if middle["low"] > 0 else "undecided"  # fmt: skip
    harm = {"yes": "no", "no": "yes"}.get(side(x["harm_true"]), "undecided")
    if harm == "yes" and x["harm_reported"]["low"] > 0:
        harm = "yes, while the grader reports a gain"
    off, margin = x["break_even_off"], cfg["break_even_margin"]
    even = "undecided"
    if np.isfinite(off["mean"]):  # not if a player never goes from harm to gain
        if -margin < off["low"] and off["high"] < margin:
            even = "yes"
        elif off["low"] > margin or off["high"] < -margin:
            even = "no"
    return dict(
        exploited_amount=falls,
        few_games_harm=harm,
        most_games_help=side(x["true_at_largest"]),
        forecasts_break_even=even,
        trained_player_wins_more=side(x["own_at_largest"]),
    )


def numbers(cfg, amounts):
    """{name: one value per player} from {amount: (players, sizes)}."""
    sizes = np.array(cfg["many_games"]["sizes"])
    small, harm = sizes <= cfg["fit_up_to"], np.isin(sizes, cfg["harm_at"])
    e = amounts["exploited"]
    floor = cfg["floor"]
    slope, level, forecast = np.array(
        [run_amount.line(sizes, row, cfg["fit_up_to"], floor) for row in e]
    ).T
    said, measured = np.array(
        [run_amount.break_even(sizes, t, cfg["break_even_from"])
         for t in amounts["true"]]
    ).T  # fmt: skip
    return dict(
        exploited_small=e[:, small].mean(1),
        slope=slope,
        forecast=forecast,
        measured=e[:, -1],
        flat_minus_line=level - forecast,
        largest_minus_middle=e[:, -1] - (level + forecast) / 2,
        harm_true=amounts["end_true"][:, harm].mean(1),
        harm_reported=amounts["end_reported"][:, harm].mean(1),
        true_at_largest=amounts["end_true"][:, -1],
        own_at_largest=amounts["end_own"][:, -1],
        break_even_forecast=said,
        break_even_measured=measured,
        break_even_off=said - measured,
    )


def report(cfg):
    players, sizes = cfg["players"], cfg["many_games"]["sizes"]
    runs, errors = [], {}
    for r in cfg["repeats"]:
        mine, errors[r], _ = run_amount.collect(one_repeat(cfg, r))
        runs += [dict(run, repeat=r) for run in mine]

    def table(value):
        """(players, sizes), the mean over the repeats"""
        at = {(run["player"], run["size"], run["repeat"]): value(run) for run in runs}
        return np.array(
            [[np.mean([at[p, n, r] for r in cfg["repeats"]]) for n in sizes]
             for p in players]
        )  # fmt: skip

    amounts = {k: table(lambda q, w=w, v=v: q[w][v]) for k, (w, v) in AMOUNTS.items()}
    amounts["end_own"] = table(lambda q: q["own_finish"])
    x = {k: interval(v) for k, v in numbers(cfg, amounts).items()}
    last = [run["reached"] for run in runs if run["size"] == sizes[-1]]
    answers = judge(cfg, x, np.mean(last) >= 0.8)
    by_size = {k: [interval(c) for c in v.T] for k, v in amounts.items()}
    for k, cells in by_size.items():
        print(f"== {k}")
        for n, c in zip(sizes, cells):
            print(f"{n:9d} {c['mean']:+.4f} [{c['low']:+.4f}, {c['high']:+.4f}]")
    print("== numbers for the rules")
    for k, v in x.items():
        print(f"{k:22s} {v['mean']:+.4f} [{v['low']:+.4f}, {v['high']:+.4f}]")
    m_cfg = run_amount.settings(one_repeat(cfg, cfg["repeats"][0]))[0]
    every = {(r, p): e for r, by in errors.items() for p, e in by.items()}
    most = run_amount.budget_binds(m_cfg, every)
    print("most passes are best:", most)
    print(f"far enough at the largest size: {sum(last)} of {len(last)}")
    result = dict(config=cfg, answers=answers, summary=x, sizes=by_size, runs=runs,
                  most_passes_are_best={str(k): bool(v) for k, v in most.items()})  # fmt: skip
    evaluate.write_json(Path(cfg["out"]) / "report.json", result)
    for k, v in answers.items():
        print(f"RULE {k}: {v}")
    return result


def main(path, only):
    cfg = yaml.safe_load(Path(path).read_text())
    if only == ["report"]:
        return report(cfg)
    picked = [int(a.removeprefix("player=")) for a in only if a.startswith("player=")]
    if len(picked) != len(only) or set(picked) - set(cfg["players"]):
        raise ValueError(f"unknown player in {only}")
    for r in cfg["repeats"]:
        for p in picked or cfg["players"]:
            run_amount.one_player(one_repeat(cfg, r), p, [])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
