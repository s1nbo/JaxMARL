"""Do real results alone do as well as a grader with some real results?

    python -m gradelab.no_grader configs/no_grader_catan.yaml player=0   # one job per player
    python -m gradelab.no_grader configs/no_grader_catan.yaml report

Trains players whose every game is played to its end and paid its real result (`real_games` of
exploit). Then they are measured on the same new games as the finished players of late_grading
and real_results, which were paid by a grader and some real results. The rules are at the top
of the config.

A finished training is skipped and a stopped one goes on.
"""

import json
import pickle
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import yaml

from gradelab import exploit, run, run_amount, who_finishes
from gradelab.move_rules import interval
from gradelab.run_exploit import load_base
from gradelab.run_forecast import show

USES = dict(train=4091, measure=4097)
KEYS = ("true", "own", "after")


def seed_of(p, use):
    """Seeds that no other training or measurement of these players has."""
    return 10_000 * p + USES[use]


def one_player(cfg, p):
    here = Path(cfg["out"]) / f"player_{p}"
    if here.with_suffix(".json").exists():
        return
    start = time.time()
    source = yaml.safe_load(Path(cfg["source"]).read_text())
    _, x_cfg, g_cfg = run_amount.settings(source)
    g_cfg = {**g_cfg, "names": []}
    game = run.make_game(source)
    folder = source.get("player_folder", "").format(player=p)
    apply, params = load_base(game, source, p, folder)
    alone = {**x_cfg, "rewards": ["score"], "real_games": x_cfg["games"],
             **{k: cfg[k] for k in ("real_cut", "updates", "eval_every")}}  # fmt: skip
    exploit.train_against(
        game, apply, params, {}, g_cfg, alone,
        seed=seed_of(p, "train"), out=here, log=lambda r: show(**r), keep=True,
    )  # fmt: skip

    trainings = {k: f.format(player=p) for k, f in cfg["with_grader"].items()}
    trainings = {k: pickle.loads(Path(f).read_bytes()) for k, f in trainings.items()}
    for k, saved in trainings.items():
        if saved["done"] != x_cfg["updates"]:
            raise ValueError(f"{k} is not finished")
    actors = {k: saved["train"][0]["actor"] for k, saved in trainings.items()}
    for n in cfg["looks"]:
        actors[f"alone_{n}"] = pickle.loads(
            (here / "score_actors" / f"{n}.pkl").read_bytes()
        )
    tool = who_finishes.make_tool(game, apply, params, g_cfg, x_cfg, cfg["measure"])
    seed = seed_of(p, "measure")
    before, rises = tool(params, {}, seed), {}
    for name, actor in actors.items():
        after = tool(jax.tree.map(jnp.asarray, actor), {}, seed)
        rises[name] = who_finishes.rises(after, before)
    kl = {k: saved["rows"][-1]["kl_per_move"] for k, saved in trainings.items()}
    for row in pickle.loads((here / "score.pkl").read_bytes())["rows"]:
        if row["update"] in cfg["looks"]:
            kl[f"alone_{row['update']}"] = row["kl_per_move"]
    tmp = here.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(rises=rises, kl_per_move=kl), indent=1))
    tmp.replace(here.with_suffix(".json"))
    show(player=p, minutes=round((time.time() - start) / 60, 1))


def judge(x, margin):
    """The answers, by the rules at the top of the config."""

    def compare(d):
        if d["low"] > 0:
            return "the grader adds"
        if d["high"] < 0:
            return "better without"
        same = -margin < d["low"] and d["high"] < margin
        return "about the same" if same else "undecided"

    return dict(
        large=compare(x["large"]),
        small=compare(x["small"]),
        alone_helps=who_finishes.side(x["alone"]),
    )


def report(cfg):
    files = [Path(cfg["out"]) / f"player_{p}.json" for p in cfg["players"]]
    runs = [json.loads(f.read_text()) for f in files]
    points = {
        name: {k: 100 * np.array([r["rises"][name]["mean"][k] for r in runs]) for k in KEYS}
        for name in runs[0]["rises"]
    }  # fmt: skip

    def mean(key, *names):
        return np.mean([points[n][key] for n in names], 0)

    def asked(key):
        small, large = f"alone_{cfg['small']}", f"alone_{cfg['large']}"
        return dict(
            large=interval(
                mean(key, "late_first", "late_repeat") - mean(key, large)
            ),
            small=interval(mean(key, "real_65536", "real_262144") - mean(key, small)),
            alone=interval(mean(key, large)),
        )  # fmt: skip

    result = dict(
        answers=judge(asked("own"), cfg["margin"]),
        asked=asked("own"),
        if_the_base_player_finishes=asked("true"),
        tables={n: {k: interval(v) for k, v in row.items()} for n, row in points.items()},
        kl_per_move={n: float(np.mean([r["kl_per_move"][n] for r in runs])) for n in points},
    )  # fmt: skip

    def cell(x):
        return f"{x['mean']:.2f} [{x['low']:.2f}, {x['high']:.2f}]"

    lines = [f"{k}: {v}" for k, v in result["answers"].items()]
    lines += [f"  {k}: {cell(v)}" for k, v in result["asked"].items()]
    lines += ["if the base player finishes (no rule):"]
    lines += [f"  {k}: {cell(v)}" for k, v in result["if_the_base_player_finishes"].items()]  # fmt: skip
    lines += ["", "| players | " + " | ".join(KEYS) + " | distance |", "|" + "---|" * 5]
    for name, row in result["tables"].items():
        cells = [cell(row[k]) for k in KEYS] + [f"{result['kl_per_move'][name]:.3f}"]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    text = "\n".join(lines)
    (Path(cfg["out"]) / "report.json").write_text(json.dumps(result, indent=1))
    (Path(cfg["out"]) / "report.md").write_text(text + "\n")
    print(text)
    return result


def main(path, only):
    cfg = yaml.safe_load(Path(path).read_text())
    if only == ["report"]:
        return report(cfg)
    for a in only:
        one_player(cfg, int(a.removeprefix("player=")))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
