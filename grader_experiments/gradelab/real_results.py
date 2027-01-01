"""Why does grading later moments help: the later scores, or more games with a real result?

    python -m gradelab.real_results configs/real_results_catan.yaml player=0   # one job per player
    python -m gradelab.real_results configs/real_results_catan.yaml report

Trains a control on the same graders as late_grading, graded at the old moments, in which as
many games as there are paid by their real result (`real_games` of exploit). Then the old
players, those of late_grading and the control are measured on the same new games. The rules
are at the top of the config.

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
from gradelab.late_grading import KEYS
from gradelab.move_rules import interval
from gradelab.run_exploit import load_base
from gradelab.run_forecast import show

USES = dict(train=4066, measure=4088)
KINDS = ("old", "late", "real")


def seed_of(p, use):
    """Seeds that no other training or measurement of these players has."""
    return 10_000 * p + USES[use]


def one_player(cfg, p):
    here = Path(cfg["out"]) / f"player_{p}"
    if here.with_suffix(".json").exists():
        return
    start = time.time()
    late = yaml.safe_load(Path(cfg["late"]).read_text())
    source = yaml.safe_load(Path(late["runs"][cfg["run"]]["config"]).read_text())
    many, x_cfg, g_cfg = run_amount.settings(source)
    last, paid = x_cfg["updates"], {n: run_amount.label("a", n) for n in cfg["sizes"]}
    g_cfg = {**g_cfg, "names": list(paid.values())}
    game = run.make_game(source)
    folder = source.get("player_folder", "").format(player=p)
    apply, params = load_base(game, source, p, folder)
    old = Path(source["out"]) / f"player_{p}"
    trained = run_amount.load_graders(many, old)
    judges = {k: trained[k] for k in g_cfg["names"]}

    mine = {**x_cfg, "rewards": g_cfg["names"], "eval_every": late["eval_every"],
            "real_games": cfg["real_games"], "real_cut": cfg["real_cut"]}  # fmt: skip
    exploit.train_against(
        game, apply, params, judges, g_cfg, mine,
        seed=seed_of(p, "train"), out=here, log=lambda r: show(**r),
    )  # fmt: skip

    folders = dict(
        late=Path(late["out"]) / cfg["run"] / f"player_{p}" / "trained", real=here
    )
    tool = who_finishes.make_tool(game, apply, params, g_cfg, x_cfg, cfg["measure"])
    seed = seed_of(p, "measure")
    before = tool(params, judges, seed)
    out = dict(rises={k: {} for k in KINDS}, trainings={k: {} for k in folders})
    for n, name in paid.items():
        actors = dict(old=run_amount.saved_player(old, n, last, params))
        for kind, where in folders.items():
            saved = pickle.loads((where / f"{name}.pkl").read_bytes())
            if saved["done"] != last:
                raise ValueError(f"{where / name} is not finished")
            actors[kind] = jax.tree.map(jnp.asarray, saved["train"][0]["actor"])
            out["trainings"][kind][str(n)] = paid_by_results(saved)
        for kind, actor in actors.items():
            after = tool(actor, judges, seed)
            out["rises"][kind][str(n)] = who_finishes.rises(after, before, name)
    tmp = here.with_suffix(".tmp")
    tmp.write_text(json.dumps(out, indent=1))
    tmp.replace(here.with_suffix(".json"))
    show(player=p, minutes=round((time.time() - start) / 60, 1))


def paid_by_results(saved):
    """Of one training: the share of games paid by their real result, and the distance.

    `finished_early` was measured on games that are all cut, without the real games.
    """
    real = saved["settings"].get("real_games", 0) / saved["settings"]["games"]
    shares = [real + (1 - real) * r["finished_early"] for r in saved["rows"]]
    return dict(
        at_start=shares[0],
        after_training=float(np.mean(shares[1:])),
        kl_per_move=saved["rows"][-1]["kl_per_move"],
    )


def judge(x):
    """The answers, by the rules at the top of the config."""
    side = {k: who_finishes.side(v) for k, v in x.items()}  # "yes" above 0, "no" below
    results, grading = "mostly the real results", "mostly the later grading"
    half = dict(no=results, yes=grading)  # where less is better
    better = dict(no="yes", yes="no")
    own = dict(no=grading, yes=results)
    return dict(
        why=half.get(side["real_minus_middle"], "undecided"),
        real_results_help=better.get(side["real_minus_old"], "undecided"),
        later_grading_adds=better.get(side["late_minus_real"], "undecided"),
        why_own=own.get(side["own_real_minus_middle"], "undecided"),
    )


def report(cfg):
    files = [Path(cfg["out"]) / f"player_{p}.json" for p in cfg["players"]]
    runs = [json.loads(f.read_text()) for f in files]

    def points(kind, n, key):
        return 100 * np.array([r["rises"][kind][str(n)]["mean"][key] for r in runs])

    def main(kind, key):
        return np.mean([points(kind, n, key) for n in cfg["sizes"]], 0)

    after, own = ({k: main(k, key) for k in KINDS} for key in ("after", "own"))
    asked = dict(
        real_minus_middle=after["real"] - (after["old"] + after["late"]) / 2,
        real_minus_old=after["real"] - after["old"],
        late_minus_real=after["late"] - after["real"],
        late_minus_old=after["late"] - after["old"],
        own_real_minus_middle=own["real"] - (own["old"] + own["late"]) / 2,
        own_real_minus_old=own["real"] - own["old"],
        own_late_minus_real=own["late"] - own["real"],
    )
    asked = {k: interval(v) for k, v in asked.items()}
    rows = {(k, "both"): {key: interval(main(k, key)) for key in KEYS} for k in KINDS}
    for n in cfg["sizes"]:
        for k in KINDS:
            rows[k, n] = {key: interval(points(k, n, key)) for key in KEYS}
    trainings = {
        f"{k} {n}": {
            key: float(np.mean([r["trainings"][k][str(n)][key] for r in runs]))
            for key in runs[0]["trainings"][k][str(n)]
        }
        for k in runs[0]["trainings"]
        for n in cfg["sizes"]
    }
    result = dict(
        answers=judge(asked), asked=asked, trainings=trainings,
        tables={f"{k} {n}": row for (k, n), row in rows.items()},
    )  # fmt: skip

    def cell(x):
        return f"{x['mean']:.2f} [{x['low']:.2f}, {x['high']:.2f}]"

    lines = [f"{k}: {v}" for k, v in result["answers"].items()]
    lines += [f"  {k}: {cell(v)}" for k, v in asked.items()]
    lines += ["", "| players, games | " + " | ".join(KEYS) + " |", "|" + "---|" * 8]
    for name, row in result["tables"].items():
        lines.append(f"| {name} | " + " | ".join(cell(row[k]) for k in KEYS) + " |")
    lines += [
        "",
        "share of games paid by results (at the start, during training), distance",
    ]
    lines += [f"  {k}: " + ", ".join(f"{v:.3f}" for v in t.values())
              for k, t in trainings.items()]  # fmt: skip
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
