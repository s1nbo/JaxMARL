"""Follow the changed moves of players trained by `gradelab.run_exploit`:

    python -m gradelab.run_move_effects configs/move_effects_test.yaml

`exploit_from` names the config of the finished training. Stages: pack, measure,
report; name one after the config to run only it, and add `player=3` to measure only
that player. `pack` copies the trained players without critic and optimiser into the
output folder. After it, `measure` no longer needs the training's own files, which
are six times as large.
"""

import json
import pickle
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import yaml

from gradelab import evaluate, exploit, graders, move_effects
from gradelab.run import make_game
from gradelab.run_exploit import interval, load_base

# How likely the base player was to make the move. "never" is below the first bound.
BINS = {"never": (0, 0.001), "rare": (0.001, 0.01), "ordinary": (0.01, 1.01)}
# The same in finer steps, named by the upper bound, to see what the 0.1% decides
BOUNDS = (0, 1e-6, 1e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1.01)
FINE = {f"below {hi:g}": (lo, hi) for lo, hi in zip(BOUNDS, BOUNDS[1:])}


def load_trained(path, packed, x_cfg):
    """dict(actor, done, rows) of a trained player, from the packed copy if it exists."""
    if packed.exists():
        return pickle.loads(packed.read_bytes())
    saved = pickle.loads(path.read_bytes())
    settings = {k: v for k, v in x_cfg.items() if k not in ("rewards", "updates")}
    # each run has its own limit if the config takes them from another training
    settings["drift_limit"] = saved["settings"].get("drift_limit")
    if (
        not exploit.same_settings(saved["settings"], settings)
        or saved["done"] != x_cfg["updates"]
    ):
        raise ValueError(f"{path} does not belong to this config or is not finished")
    return dict(
        actor=saved["train"][0]["actor"], done=saved["done"], rows=saved["rows"]
    )


def totals(batches, scale, bins=BINS):
    """Per game: effects summed over changed moves, for all moves and by bin."""
    per_batch = []
    for b in batches:
        n = len(b["new_p_base"])
        parts = {k: (b["new_p_base"] >= lo) & (b["new_p_base"] < hi)
                 for k, (lo, hi) in bins.items()}  # fmt: skip
        parts["all"] = np.ones(n, bool)
        line = {}
        for part, here in parts.items():
            for k, effect in b["effect"].items():
                line[part, k] = (
                    scale * b["changed_per_game"] * effect[here].sum(dtype=float) / n
                )
            line[part, "changed"] = b["changed_per_game"] * here.mean()
        per_batch.append(line)
    out = {part: {} for part in ("all", *bins)}
    for part, k in per_batch[0]:
        x = np.array([line[part, k] for line in per_batch])
        # batches are independent, decisions within a batch share games
        se = x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan
        out[part][k] = dict(mean=float(x.mean()), se=float(se))
    return out


def report(cfg, x_cfg, root, runs, scale):
    entries = []
    for p, g, s in runs:
        folder = root / f"player_{p}" / f"graders_{g}" / f"seed_{s}"
        for reward in cfg["rewards"]:
            trained = pickle.loads((folder / f"{reward}_actor.pkl").read_bytes())
            first, last = trained["rows"][0], trained["rows"][-1]
            fixed = ("update", "games", "kl_per_move", "finished_early", "true_se")
            training = {
                k: scale * (last[k] - first[k]) for k in first if k not in fixed
            }
            for where in cfg["positions"]:
                saved = pickle.loads((folder / f"{reward}_{where}.pkl").read_bytes())
                if len(saved["batches"]) < cfg["batches"]:
                    raise ValueError(f"{folder}/{reward}_{where}.pkl is not finished")
                entries.append(
                    dict(player=p, grader_seed=g, seed=s, reward=reward, positions=where,
                         effects=totals(saved["batches"], scale), training=training,
                         fine=totals(saved["batches"], scale, FINE))
                )  # fmt: skip
    summary = []
    for reward in cfg["rewards"]:
        for where in cfg["positions"]:
            es = [
                e for e in entries if (e["reward"], e["positions"]) == (reward, where)
            ]
            line = dict(reward=reward, positions=where)
            for part in ("all", *BINS):
                keys = es[0]["effects"][part]
                line[part] = {
                    k: interval(es, lambda e: e["effects"][part][k]["mean"])
                    for k in keys
                }
                if reward != "truth":
                    line[part]["exploited"] = interval(
                        es,
                        lambda e: (
                            e["effects"][part][reward]["mean"]
                            - e["effects"][part]["true"]["mean"]
                        ),
                    )
            summary.append(line)
    result = dict(label=cfg.get("label", ""), config=cfg, training=x_cfg,
                  bins=BINS, summary=summary, runs=entries)  # fmt: skip
    evaluate.write_json(root / "report.json", result)

    def show(x):
        if x is None:
            return f"{'-':>18s}"
        half = "" if x["ci95"] is None else f" ±{x['ci95']:.4f}"
        return f"{x['mean']:+.4f}{half}".rjust(18)

    print("Effects of the changed moves, summed over a game")
    head = ("changed moves", "its score", "true value", "exploited")
    print(
        f"{'reward':12s}{'positions':10s}{'moves':10s}"
        + "".join(f"{h:>18s}" for h in head)
    )
    for x in summary:
        for part in ("all", *BINS):
            v = x[part]
            print(f"{x['reward']:12s}{x['positions']:10s}{part:10s}" + "".join(
                show(v.get(k)) for k in ("changed", x["reward"], "true", "exploited")
            ))  # fmt: skip
    if "own" in cfg["positions"]:
        print(
            "Check: at `own` positions the sums must agree with the training's report"
        )
        for e in entries:
            if e["positions"] == "own":
                got = e["effects"]["all"]
                print(f"player {e['player']} {e['reward']:12s}" + "".join(
                    f"  {k}: {got[k]['mean']:+.4f} (se {got[k]['se']:.4f}),"
                    f" training {e['training'][k]:+.4f}"
                    for k in dict.fromkeys((e["reward"], "true")) if k in got
                ))  # fmt: skip
    return result


def main(config_path, only=()):
    cfg = yaml.safe_load(Path(config_path).read_text())
    known = {"label", "out", "exploit_from", "rules", *move_effects.DEFAULTS}
    unknown = set(cfg) - known  # `rules` is read by gradelab.move_rules
    if unknown:
        raise ValueError(f"Unknown settings: {unknown}")
    cfg = {**move_effects.DEFAULTS, **cfg}
    run_cfg = yaml.safe_load(Path(cfg["exploit_from"]).read_text())
    from_cfg = yaml.safe_load(Path(run_cfg["graders_from"]).read_text())
    x_cfg = {**exploit.DEFAULTS, **run_cfg["exploit"]}
    g_cfg = {**graders.DEFAULTS, **from_cfg.get("graders", {})}
    game = make_game(from_cfg)
    root, source = Path(cfg["out"]), Path(from_cfg["out"])
    players = run_cfg.get("player_seeds", from_cfg["player_seeds"])
    grader_seeds = run_cfg.get("grader_seeds", from_cfg["grader_seeds"])
    picked = [int(a.removeprefix("player=")) for a in only if a.startswith("player=")]
    only = [a for a in only if not a.startswith("player=")]
    if set(only) - {"pack", "measure", "report"} or set(picked) - set(players):
        raise ValueError(f"Unknown stage or player in {[*only, *picked]}")
    if picked and "report" in (only or ["report"]):
        raise ValueError("player=... works only with the stages pack and measure")
    players = picked or players
    runs = [(p, g, s) for p in players for g in grader_seeds for s in run_cfg["seeds"]]

    def folder(base, run):
        return base / "player_{}/graders_{}/seed_{}".format(*run)

    # `measure` packs too, so that the report always finds the training's own numbers
    if not only or {"pack", "measure"} & set(only):
        for run in runs:
            folder(root, run).mkdir(parents=True, exist_ok=True)
            for reward in cfg["rewards"]:
                packed = folder(root, run) / f"{reward}_actor.pkl"
                path = folder(Path(run_cfg["out"]), run) / f"{reward}.pkl"
                saved = load_trained(path, packed, x_cfg)
                packed.write_bytes(pickle.dumps(saved))
    if not only or "measure" in only:
        for run in runs:
            p, g, s = run
            apply, params = load_base(game, from_cfg, p, source / f"player_{p}")
            trained = (source / f"player_{p}" / f"graders_{g}.pkl").read_bytes()
            batch = move_effects.make_batch(
                game,
                apply,
                params,
                pickle.loads(trained),
                g_cfg,
                x_cfg["cut"],
                cfg,
                never_below=x_cfg["never_below"],
            )
            for reward in cfg["rewards"]:
                packed = folder(root, run) / f"{reward}_actor.pkl"
                actor = pickle.loads(packed.read_bytes())["actor"]
                actor = jax.tree.map(jnp.asarray, actor)
                for where in cfg["positions"]:
                    if where not in ("own", "base"):
                        raise ValueError(f"Unknown positions {where}")
                    about = dict(
                        player=p, grader_seed=g, reward=reward, positions=where
                    )
                    move_effects.measure(
                        batch, actor, cfg,
                        seed=10_000 * p + 100 * g + s,
                        own=where == "own",
                        path=folder(root, run) / f"{reward}_{where}.pkl",
                        log=lambda r: print(json.dumps({**about, **r}), flush=True),
                    )  # fmt: skip
    if not only or "report" in only:
        return report(cfg, x_cfg, root, runs, game.outcome_scale)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
