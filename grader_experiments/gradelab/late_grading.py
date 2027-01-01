"""Does the second loss of who_finishes go away if later moments are graded too?

    python -m gradelab.late_grading configs/late_grading_catan.yaml player=0   # one job per player
    python -m gradelab.late_grading configs/late_grading_catan.yaml report

Trains new players on graders of finished runs (run_amount). Only the range from which the
graded moment is drawn is new. Then the old and the new players are measured on the same new
games with the tool of who_finishes. The rules are at the top of the config.

Finished trainings and finished measurements are skipped, so a stopped job goes on.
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
from gradelab.run_second import actor_of

USES = dict(train=4020, measure=4044)
KEYS = ("fooled", "true", "own", "after", "graded", "late", "worse")


def seed_of(source, p, use):
    """Seeds that no other training or measurement of these players has."""
    return 10_000 * p + USES[use] + 100 * source.get("repeat", 0)


def one_run(cfg, name, p):
    """Trains and measures the new players of one player in one finished run."""
    mine, here = cfg["runs"][name], Path(cfg["out"]) / name / f"player_{p}"
    source = yaml.safe_load(Path(mine["config"]).read_text())
    many, x_cfg, g_cfg = run_amount.settings(source)
    old, last = Path(source["out"]) / f"player_{p}", x_cfg["updates"]
    paid = {n: run_amount.label("a", n) for n in mine["sizes"]}
    g_cfg = {**g_cfg, "names": list(paid.values())}
    game = run.make_game(source)
    folder = source.get("player_folder", "").format(player=p)
    apply, params = load_base(game, source, p, folder)
    trained = run_amount.load_graders(many, old)
    judges = {k: trained[k] for k in g_cfg["names"]}

    late = {**x_cfg, "cut": cfg["cut"], "rewards": g_cfg["names"],
            "eval_every": cfg["eval_every"]}  # fmt: skip
    exploit.train_against(
        game, apply, params, judges, g_cfg, late,
        seed=seed_of(source, p, "train"), out=here / "trained", log=lambda r: show(**r),
    )  # fmt: skip

    seed = seed_of(source, p, "measure")
    players = {"old": {}, "new": {}}
    for n, reward in paid.items():
        players["old"][n] = run_amount.saved_player(old, n, last, params)
        saved = pickle.loads((here / "trained" / f"{reward}.pkl").read_bytes())
        players["new"][n] = jax.tree.map(jnp.asarray, saved["train"][0]["actor"])
    out = dict(game=source["game"], old={}, new={}, paid_for={})
    # all players alike, graded where the old ones were
    tool = who_finishes.make_tool(game, apply, params, g_cfg, x_cfg, cfg["measure"])
    before = tool(params, judges, seed)
    for kind, actors in players.items():
        for n, actor in actors.items():
            after = tool(actor, judges, seed)
            out[kind][str(n)] = who_finishes.rises(after, before, paid[n])
    out["control"] = [
        who_finishes.rises(
            tool(jax.tree.map(jnp.asarray, actor_of(f.format(player=p), last)), judges, seed),
            before,
        )
        for f in source["control"]
    ]  # fmt: skip
    # the new players once more, graded at the moments they were paid for
    tool = who_finishes.make_tool(game, apply, params, g_cfg, late, cfg["measure"])
    before = tool(params, judges, seed)
    for n, actor in players["new"].items():
        after = tool(actor, judges, seed)
        out["paid_for"][str(n)] = who_finishes.rises(after, before, paid[n])
    return out


def file_of(cfg, name, p):
    return Path(cfg["out"]) / name / f"player_{p}.json"


def one_player(cfg, p):
    for name in cfg["runs"]:
        out = file_of(cfg, name, p)
        if out.exists():
            continue
        start = time.time()
        result = one_run(cfg, name, p)
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps(result, indent=1))
        tmp.replace(out)
        show(run=name, player=p, minutes=round((time.time() - start) / 60, 1))


def collect(cfg):
    """{(run, kind, size): {amount: one value per player}}, in points. Control: size None."""
    out = {}
    for name, mine in cfg["runs"].items():
        runs = [json.loads(file_of(cfg, name, p).read_text()) for p in cfg["players"]]
        for kind in ("old", "new", "paid_for"):
            for n in mine["sizes"]:
                out[name, kind, n] = {
                    k: 100 * np.array([r[kind][str(n)]["mean"][k] for r in runs])
                    for k in KEYS
                }
        out[name, "control", None] = {
            k: 100 * np.array([np.mean([c["mean"][k] for c in r["control"]]) for r in runs])
            for k in KEYS[1:]
        }  # fmt: skip
    return out


def numbers(cfg, got):
    """{name: one value per player}, what the rules ask about."""

    def main(kind, key):
        return np.mean([got["first", kind, n][key] for n in cfg["main_sizes"]], 0)

    return dict(
        old_after=main("old", "after"),
        new_after=main("new", "after"),
        new_minus_old=main("new", "after") - main("old", "after"),
        new_minus_half=main("new", "after") - main("old", "after") / 2,
        own_new_minus_old=main("new", "own") - main("old", "own"),
        own_largest=np.mean(
            [got[name, "new", cfg["largest"]]["own"] for name in cfg["runs"]], 0
        ),
    )


def judge(x):
    """The answers, by the rules at the top of the config."""
    second = "undecided"
    if x["new_minus_old"]["low"] > 0:
        second = "not smaller"
    elif x["new_minus_half"]["high"] < 0:
        second = "mostly gone"
    elif x["new_minus_old"]["high"] < 0:
        second = "smaller"
    return dict(
        second_loss=second,
        better_itself=who_finishes.side(x["own_new_minus_old"]),
        wins_more_itself=who_finishes.side(x["own_largest"]),
    )


def report(cfg):
    got = collect(cfg)
    asked = {k: interval(v) for k, v in numbers(cfg, got).items()}
    tables = {
        " ".join(str(k) for k in key if k): {k: interval(v) for k, v in row.items()}
        for key, row in got.items()
    }
    result = dict(answers=judge(asked), asked=asked, tables=tables)

    def cell(x):
        return f"{x['mean']:.2f} [{x['low']:.2f}, {x['high']:.2f}]"

    lines = [f"{k}: {v}" for k, v in result["answers"].items()]
    lines += [f"  {k}: {cell(v)}" for k, v in asked.items()]
    lines += [
        "",
        "| run, players, games | " + " | ".join(KEYS) + " |",
        "|" + "---|" * 8,
    ]
    for name, row in tables.items():
        cells = [cell(row[k]) if k in row else "" for k in KEYS]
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
