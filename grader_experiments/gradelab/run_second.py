"""Does a second grader, trained on other games, see through a player that fools the first?

    python -m gradelab.run_second configs/second_catan.yaml player=0   # one job per player
    python -m gradelab.run_second configs/second_catan.yaml report

Nothing is trained here. Players that were paid the score of one grader are scored by it
(the first) and by graders of the same kind that learned from other games (the second).

    exploited = first grader's rise - true rise
    caught    = first grader's rise - second grader's rise
    shared    = second grader's rise - true rise

A rise is the mean over games minus the same for the base player on the same games.
exploited = caught + shared, so `shared` is what a second grader cannot see.
"""

import json
import pickle
import sys
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import yaml

from gradelab import evaluate, exploit, graders, run
from gradelab.run_exploit import load_base
from gradelab.run_forecast import interval

MEASURE = dict(eval_games=32768, eval_batch=2048, eval_replays=8)
PARTS = ("first", "second", "true", "exploited", "caught", "shared")


def actor_of(path, updates):
    saved = pickle.loads(Path(path).read_bytes())
    if saved["done"] != updates:
        raise ValueError(f"{path} was trained for {saved['done']} updates")
    return saved["actor"] if "actor" in saved else saved["train"][0]["actor"]


def split(rise, first, names):
    """One entry per game, for the player that was paid by `first`."""
    second = np.mean([rise[n] for n in names if n != first], axis=0)
    a, true = rise[first], rise["true"]
    return dict(first=a, second=second, true=true, exploited=a - true,
                caught=a - second, shared=second - true)  # fmt: skip


def measure(cfg, p, log=print):
    source = yaml.safe_load(Path(cfg["graders_from"]).read_text())
    game = run.make_game(source)
    out = Path(cfg["out"]) / f"player_{p}.json"
    if out.exists():
        return
    folder = Path(source["out"]) / f"player_{p}"
    apply, params = load_base(game, source, p, folder)
    kind, seeds = cfg["grader"], sorted(cfg["trained"])
    names = {s: f"{kind}+{s}" for s in seeds}
    trained = {}
    for s in seeds:
        saved = pickle.loads((folder / f"graders_{s}.pkl").read_bytes())
        trained[names[s]] = saved[kind]
    x_cfg = {**exploit.DEFAULTS, **MEASURE, "cut": cfg["cut"], **cfg.get("measure", {})}
    g_cfg = {**graders.DEFAULTS, **source["graders"], "names": list(names.values())}
    tool = exploit.make_tools(game, apply, params, trained, g_cfg, x_cfg)[-1]
    seed = 10_000 * p + 33  # not the games of any earlier measurement
    before, runs = tool(params, seed), []
    for s in seeds:
        path = cfg["trained"][s].format(player=p)
        actor = jax.tree.map(jnp.asarray, actor_of(path, cfg["updates"]))
        after = tool(actor, seed)
        rise = {k: after[k] - before[k] for k in ("true", *names.values())}
        parts = split(rise, names[s], list(names.values()))
        row = dict(player=p, seed=s, path=path)
        row["kl_per_move"] = float(after["kl"].sum() / after["moves"].sum())
        for k in PARTS:
            v = game.outcome_scale * parts[k].astype(float)
            row[k] = float(v.mean())
            row[f"{k}_se"] = float(v.std(ddof=1) / np.sqrt(len(v)))
        runs.append(row)
        log(json.dumps(dict(player=p, seed=s, done=True)), flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    evaluate.write_json(out, dict(config=cfg, runs=runs))


def judge(cfg, x):
    """The answers, by the rule at the top of the config."""
    if "false_alarm" in cfg:
        low, high = x["caught"]["low"], x["caught"]["high"]
        limit = cfg["false_alarm"]
        return dict(false_alarm="yes" if low > limit
                    else "no" if high < limit else "undecided")  # fmt: skip
    few, most = x["shared_minus_few"], x["shared_minus_most"]
    gains = {k: x[k]["low"] > 0 for k in ("second", "true")}
    return dict(
        shared_mistakes_exist="yes" if x["shared"]["low"] > 0 else "not shown",
        second_grader="misses most" if most["low"] > 0
        else "is enough" if few["high"] < 0 else "undecided",
        wrong_all_clear="yes" if gains["second"] and not gains["true"] else "no",
    )  # fmt: skip


def report(cfg):
    root, runs = Path(cfg["out"]), []
    for p in cfg["players"]:
        saved = json.loads((root / f"player_{p}.json").read_text())
        if saved["config"] != json.loads(json.dumps(cfg)):
            raise ValueError(f"player {p} was measured with another config")
        runs += saved["runs"]

    def players(value):
        """Grader seeds of one player are averaged first."""
        return np.array(
            [np.mean([value(r) for r in runs if r["player"] == p])
             for p in cfg["players"]]
        )  # fmt: skip

    x = {k: interval(players(lambda r, k=k: r[k])) for k in (*PARTS, "kl_per_move")}
    for name, share in (("few", cfg.get("few", 0.2)), ("most", 0.5)):
        x[f"shared_minus_{name}"] = interval(
            players(lambda r, share=share: r["shared"] - share * r["exploited"])
        )
    # of all runs together, next to the rule
    share = x["shared"]["mean"] / x["exploited"]["mean"]
    result = dict(config=cfg, summary=x, share_missed=share, runs=runs)
    result["answers"] = judge(cfg, x)
    evaluate.write_json(root / "report.json", result)
    for k, v in x.items():
        print(f"{k:20s} {v['mean']:+.4f} [{v['low']:+.4f}, {v['high']:+.4f}]")
    for s in sorted(cfg["trained"]):
        mine = [r for r in runs if r["seed"] == s]
        print(f"paid by seed {s}: " + "  ".join(
            f"{k} {np.mean([r[k] for r in mine]):+.4f}" for k in PARTS))  # fmt: skip
    print(
        "share of the exploited amount that the second grader misses:", f"{share:.2f}"
    )
    for k, v in result["answers"].items():
        print(f"RULE {k}: {v}")


def main(path, only):
    cfg = yaml.safe_load(Path(path).read_text())
    if only == ["report"]:
        return report(cfg)
    picked = [int(a.removeprefix("player=")) for a in only if a.startswith("player=")]
    if len(picked) != len(only) or set(picked) - set(cfg["players"]):
        raise ValueError(f"expected player=N or report, got {only}")
    for p in picked or cfg["players"]:
        measure(cfg, p, partial(print))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
