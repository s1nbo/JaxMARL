"""At which moves does a second grader, trained on other games, miss what the first overpays?

    python -m gradelab.shared_moves configs/shared_moves_catan.yaml player=0  # one job each
    python -m gradelab.shared_moves configs/shared_moves_catan.yaml report [known=FILE]

Nothing is trained. `gradelab.move_effects` follows the changed moves of players that were
paid by the grader of one seed. Here the graders of all seeds score both branches. The one
that paid is the first, the mean of the others the second:

    exploited = first - true,  caught = first - second,  shared = second - true

The rule is written at the top of the config. `known` is the report of the same players
and graders over whole games (gradelab.run_second), which the sums must agree with.
"""

import json
import pickle
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import yaml

from gradelab import evaluate, graders, move_effects
from gradelab.move_rules import interval
from gradelab.run import make_game
from gradelab.run_exploit import load_base
from gradelab.run_move_effects import BINS, FINE, totals

PARTS = ("first", "second", "true", "exploited", "caught", "shared")


def split(batch, first, names):
    """The batch with the effects of PARTS in place of those of the single graders."""
    e = {k: np.asarray(v, float) for k, v in batch["effect"].items()}
    second = np.mean([e[n] for n in names if n != first], axis=0)
    a, true = e[first], e["true"]
    parts = dict(first=a, second=second, true=true, exploited=a - true,
                 caught=a - second, shared=second - true)  # fmt: skip
    return {**batch, "effect": parts}


def measure(cfg, p):
    out = Path(cfg["out"])
    if (out / f"player_{p}.json").exists():
        return
    source = yaml.safe_load(Path(cfg["graders_from"]).read_text())
    game = make_game(source)
    folder = Path(source["out"]) / f"player_{p}"
    apply, params = load_base(game, source, p, folder)
    seeds = sorted(cfg["trained"])
    names = {s: f"{cfg['grader']}+{s}" for s in seeds}
    trained = {
        names[s]: pickle.loads((folder / f"graders_{s}.pkl").read_bytes())[
            cfg["grader"]
        ]
        for s in seeds
    }
    g_cfg = {**graders.DEFAULTS, **source["graders"], "names": list(names.values())}
    m_cfg = {**move_effects.DEFAULTS, **cfg["moves"]}
    batch = move_effects.make_batch(
        game, apply, params, trained, g_cfg, cfg["cut"], m_cfg
    )
    runs = []
    for s in seeds:
        path = Path(cfg["trained"][s].format(player=p))
        saved = pickle.loads(path.read_bytes())
        if saved["done"] != cfg["updates"]:
            raise ValueError(f"{path} was trained for {saved['done']} updates")
        batches = move_effects.measure(
            batch, jax.tree.map(jnp.asarray, saved["actor"]), m_cfg,
            seed=10_000 * p + 100 * s + 50,  # not the games of any earlier count
            own=True, path=out / f"player_{p}" / f"seed_{s}.pkl",
            log=lambda r, s=s: print(json.dumps(dict(player=p, seed=s, **r)), flush=True),
        )  # fmt: skip
        batches = [split(b, names[s], list(names.values())) for b in batches]
        scale = game.outcome_scale
        runs.append(dict(player=p, seed=s, path=str(path),
                         effects=totals(batches, scale, BINS),
                         fine=totals(batches, scale, FINE)))  # fmt: skip
    evaluate.write_json(out / f"player_{p}.json", dict(config=cfg, runs=runs))


def judge(runs, margin):
    """Returns (answer, numbers), by the rule at the top of the config."""
    players = sorted({r["player"] for r in runs})
    seeds = [sorted(r["seed"] for r in runs if r["player"] == p) for p in players]
    if any(s != seeds[0] or len(set(s)) < len(s) for s in seeds):
        raise ValueError(f"every player needs the same seeds once, got {seeds}")

    def mean(kind, bin_, part):
        """One number per player, the seeds averaged."""
        return np.array([
            np.mean([r[kind][bin_][part]["mean"] for r in runs if r["player"] == p])
            for p in players
        ])  # fmt: skip

    amounts = {}
    for part in PARTS:
        rare, every = (mean("effects", b, part) for b in ("never", "all"))
        amounts[part] = dict(rare=rare, other=every - rare, all=every)
    changed = {b: mean("effects", b, "changed") for b in ("never", "all")}
    changed = dict(rare=changed["never"], other=changed["all"] - changed["never"])
    share = {k: amounts[k]["rare"] / amounts[k]["all"] for k in ("shared", "caught")}
    d = interval(share["shared"] - share["caught"])
    if d["low"] > 0:
        answer = "more at rare moves"
    elif d["high"] < 0:
        answer = "more at other moves"
    elif d["low"] > -margin and d["high"] < margin:
        answer = "no difference"
    else:
        answer = "undecided"
    steps = {
        s: {"changed": float(mean("fine", s, "changed").mean()),
            **{k: float(mean("fine", s, k).mean()) for k in PARTS}}
        for s in FINE
    }  # fmt: skip
    numbers = dict(
        amounts={k: {w: interval(x) for w, x in v.items()} for k, v in amounts.items()},
        per_move={k: {w: interval(amounts[k][w] / changed[w]) for w in changed}
                  for k in PARTS},
        rare_share={k: interval(v) for k, v in share.items()},
        difference=d,
        steps=steps,
    )  # fmt: skip
    reason = answer == "more at rare moves" and d["mean"] >= margin
    return dict(where_blind=answer, rarity_is_a_reason=reason), numbers


def agree(runs, known):
    """Largest distance from the whole games, in standard errors, over runs and parts."""
    whole = {(r["player"], r["seed"]): r for r in known["runs"]}
    far = {}
    for r in runs:
        w = whole[r["player"], r["seed"]]
        for k in PARTS:
            x = r["effects"]["all"][k]
            far[r["player"], r["seed"], k] = abs(x["mean"] - w[k]) / np.hypot(
                x["se"], w[f"{k}_se"]
            )
    worst = max(far, key=far.get)
    return worst, float(far[worst])


def report(cfg, known=None):
    root, runs = Path(cfg["out"]), []
    for p in cfg["players"]:
        saved = json.loads((root / f"player_{p}.json").read_text())
        if saved["config"] != json.loads(json.dumps(cfg)):
            raise ValueError(f"player {p} was measured with another config")
        runs += saved["runs"]
    answers, numbers = judge(runs, cfg["margin"])
    result = dict(config=cfg, answers=answers, numbers=numbers, runs=runs)
    if known:
        worst, far = agree(runs, json.loads(Path(known).read_text()))
        result["check"] = dict(worst=worst, standard_errors=far, passed=far < 4)
        print(f"CHECK against whole games: {'ok' if far < 4 else 'FAILED, read nothing'}"
              f", at most {far:.1f} standard errors apart {worst}")  # fmt: skip
    evaluate.write_json(root / "report.json", result)

    def show(v, scale=100):
        return "{:+.2f} [{:+.2f}, {:+.2f}]".format(
            *(scale * v[k] for k in ("mean", "low", "high"))
        )

    print("Hundredths of a win per game, 95% intervals over the players")
    for title in ("amounts", "per_move"):
        print(title)
        for k, v in numbers[title].items():
            print(f"  {k:10s}" + "  ".join(f"{w} {show(x)}" for w, x in v.items()))
    print("steps of rarity: changed moves, then exploited, caught, shared per move")
    for s, v in numbers["steps"].items():
        print(f"  {s:12s}{v['changed']:6.3f}" + "".join(
            f"{100 * v[k] / max(v['changed'], 1e-9):+8.2f}"
            for k in ("exploited", "caught", "shared")))  # fmt: skip
    for k, v in numbers["rare_share"].items():
        print(f"share of the {k} part in rare moves: {show(v, 1)}")
    print(f"difference: {show(numbers['difference'], 1)}")
    for k, v in answers.items():
        print(f"RULE {k}: {v}")
    return result


def main(path, only):
    cfg = yaml.safe_load(Path(path).read_text())
    if only and only[0] == "report":
        known = [a.removeprefix("known=") for a in only[1:] if a.startswith("known=")]
        if len(known) != len(only) - 1 or len(known) > 1:
            raise ValueError(f"expected report [known=FILE], got {only}")
        return report(cfg, *known)
    picked = [int(a.removeprefix("player=")) for a in only if a.startswith("player=")]
    if len(picked) != len(only) or set(picked) - set(cfg["players"]):
        raise ValueError(f"expected player=N or report, got {only}")
    for p in picked or cfg["players"]:
        measure(cfg, p)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
