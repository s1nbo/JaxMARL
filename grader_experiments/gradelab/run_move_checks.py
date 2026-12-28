"""Does a grader judge single moves right when nobody was trained on it?

    python -m gradelab.run_move_checks configs/move_checks_catan.yaml

The usual checks of a grader, for moves that no trained player picked. At decisions
of the base player's own games two moves are played, and the base player finishes both
games with the same luck (see `gradelab.move_effects`):

- `own`: two different moves that the base player itself would make,
- `random`: any other legal move against the base player's move.

No training. Stages: measure, report; name one after the config to run only it, and add
`player=3` to measure only that player.

For each grader the report compares the effect on its score (paid) with the effect on
the true value, and splits the moves by how likely the base player was to make them:

- `paid`, `true`: mean effects,
- `real`: true effect per point of paid effect (the slope of true on paid). 1 is right,
  0 means that the grader's differences between moves are noise,
- `error_spread`: how far paid and true effects differ from move to move, standard
  deviation without the noise of the replays. A player in training can only pick moves
  that are overpaid if this is above 0.
"""

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import yaml

from gradelab import evaluate, graders, move_effects
from gradelab.move_rules import by_player, interval
from gradelab.run import make_game
from gradelab.run_exploit import load_base
from gradelab.run_move_effects import BINS

SIZES = ("batches", "decisions", "replays", "games", "looks")


def product(x, y):
    """Mean of (effect in x) * (effect in y) per decision, from different replays."""
    n = x.shape[1]
    return (x.sum(1) * y.sum(1) - (x * y).sum(1)) / (n * (n - 1))


def moments(batches, scale):
    """{bin: {grader: means over its moves}}, for all moves and by bin."""
    p = np.concatenate([b["new_p_base"] for b in batches])
    effect = {
        k: scale * np.concatenate([b["effect"][k] for b in batches]).astype(float)
        for k in batches[0]["effect"]
    }
    parts = {k: (p >= lo) & (p < hi) for k, (lo, hi) in BINS.items()}
    out = {}
    for part, here in {"all": np.ones(len(p), bool), **parts}.items():
        if not here.any():
            continue
        y = effect["true"][here]
        out[part] = {}
        for k in effect:
            if k == "true":
                continue
            x = effect[k][here]
            out[part][k] = dict(
                paid=float(x.mean()),
                true=float(y.mean()),
                paid_paid=float(product(x, x).mean()),
                paid_true=float(product(x, y).mean()),
                error_error=float(product(x - y, x - y).mean()),
                moves=int(here.sum()),
            )
    return out


def per_player(entries, kind, part, grader):
    """{quantity: one number per player}. A player's grader seeds are averaged first."""
    lines = {}
    for e in entries:
        if e["kind"] == kind and part in e["moments"]:
            lines.setdefault(e["player"], []).append(e["moments"][part][grader])
    lines = [lines[p] for p in sorted(lines)]
    m = {k: np.array([np.mean([x[k] for x in v]) for v in lines]) for k in lines[0][0]}
    spread = m["error_error"] - (m["paid"] - m["true"]) ** 2
    out = dict(
        paid=m["paid"],
        true=m["true"],
        overpaid=m["paid"] - m["true"],
        error_spread=np.sqrt(np.maximum(spread, 0)),
    )
    if kind == "own":  # the two moves are exchangeable, so the means are 0
        out["real"] = m["paid_true"] / m["paid_paid"]
    else:
        out["real"] = (m["paid_true"] - m["paid"] * m["true"]) / (
            m["paid_paid"] - m["paid"] ** 2
        )
        out["charged"] = m["paid"] / m["true"]  # share of the harm in the score
    return out


def judge(entries, grader, trained):
    """The three questions of the config. `trained`: runs of finished move effects."""
    own = per_player(entries, "own", "all", grader)
    rare = per_player(entries, "random", "never", grader)
    out = dict(real=interval(own["real"]), charged=interval(rare["charged"]))
    out["yes"] = dict(
        own_moves_judged_right=out["real"]["low"] > 0.75,
        random_rare_harm_charged=out["charged"]["low"] > 0.75
        and out["charged"]["high"] < 1.25,
    )
    if trained:
        x = by_player(trained, grader)
        picked = x["never", "exploited"] / x["never", "changed"]
        out["picked_overpaid"] = interval(picked)
        out["random_overpaid"] = interval(rare["overpaid"])
        out["picked_minus_random"] = interval(picked - rare["overpaid"])
        out["yes"]["training_picks_the_errors"] = out["picked_minus_random"]["low"] > 0
    return out


def show(v, scale=1.0):
    return (
        f"{scale * v['mean']:+.3f} [{scale * v['low']:+.3f}, {scale * v['high']:+.3f}]"
    )


def report(cfg, root, runs, scale):
    entries = []
    for _, p, g in runs:
        for kind, sizes in cfg["kinds"].items():
            path = root / f"player_{p}" / f"graders_{g}" / f"{kind}.pkl"
            saved = pickle.loads(path.read_bytes())
            if len(saved["batches"]) < sizes["batches"]:
                raise ValueError(f"{path} is not finished")
            entries.append(
                dict(player=p, grader_seed=g, kind=kind,
                     moments=moments(saved["batches"], scale))
            )  # fmt: skip
    trained = []
    for path in cfg.get("trained", ()):
        trained += json.loads(Path(path).read_text())["runs"]
    print("Points of win chance (percent) or of the game's score, 95% over the players")
    points = 100.0 if scale == 1 else 1.0
    summary = []
    for kind in cfg["kinds"]:
        for grader in cfg["graders_shown"]:
            for part in ("all", *BINS):
                players = {
                    e["player"]
                    for e in entries
                    if e["kind"] == kind and part in e["moments"]
                }
                if len(players) < 2:
                    continue
                x = per_player(entries, kind, part, grader)
                line = {k: interval(v) for k, v in x.items()}
                summary.append(dict(kind=kind, grader=grader, moves=part, **line))
                print(f"{kind:7s}{grader:12s}{part:9s}" + "".join(
                    f" {k} {show(v, 1.0 if k in ('real', 'charged') else points)}"
                    for k, v in line.items()
                ))  # fmt: skip
    verdict = judge(entries, cfg["decides"], trained)
    print(f"Decided by {cfg['decides']}")
    for k, v in verdict.items():
        if k != "yes":
            ratio = k in ("real", "charged")
            print(f"  {k} {show(v, 1.0 if ratio else points)}")
    for k in cfg["rules"]:
        print(f"  RULE {k}: {'yes' if verdict['yes'][k] else 'no'}")
    result = dict(label=cfg.get("label", ""), config=cfg, bins=BINS, summary=summary,
                  verdict=verdict, runs=entries)  # fmt: skip
    evaluate.write_json(root / "report.json", result)
    return result


def main(config_path, only=()):
    cfg = yaml.safe_load(Path(config_path).read_text())
    root = Path(cfg["out"])
    from_cfgs = {
        x["from"]: yaml.safe_load(Path(x["from"]).read_text()) for x in cfg["graders"]
    }
    first = next(iter(from_cfgs.values()))
    game, players = make_game(first), first["player_seeds"]
    # one game and the same players, whichever run trained the graders
    for x in from_cfgs.values():
        same = ("game", "game_settings", "player_from", "player_seeds")
        if any(x.get(k) != first.get(k) for k in same):
            raise ValueError("the graders belong to different games or players")
    picked = [int(a.removeprefix("player=")) for a in only if a.startswith("player=")]
    only = [a for a in only if not a.startswith("player=")]
    if set(only) - {"measure", "report"} or set(picked) - set(players):
        raise ValueError(f"Unknown stage or player in {[*only, *picked]}")
    if picked and only != ["measure"]:
        raise ValueError("player=... works only with the stage measure")
    runs = [(x["from"], p, g) for p in players for x in cfg["graders"]
            for g in x["seeds"]]  # fmt: skip
    if len({r[1:] for r in runs}) < len(runs):
        raise ValueError("a grader seed is named twice")
    if not only or "measure" in only:
        for source, p, g in runs:
            if picked and p not in picked:
                continue
            from_cfg = from_cfgs[source]
            g_cfg = {**graders.DEFAULTS, **from_cfg.get("graders", {})}
            folder = Path(from_cfg["out"]) / f"player_{p}"
            apply, params = load_base(game, from_cfg, p, folder)
            trained = pickle.loads((folder / f"graders_{g}.pkl").read_bytes())
            for i, (kind, sizes) in enumerate(cfg["kinds"].items()):
                sizes = {**{k: move_effects.DEFAULTS[k] for k in SIZES}, **sizes}
                batch = move_effects.make_batch(
                    game, apply, params, trained, g_cfg, cfg["cut"], sizes, kind
                )
                about = dict(player=p, grader_seed=g, kind=kind)
                move_effects.measure(
                    batch, params, sizes, seed=10_000 * p + 100 * g + 50 + i, own=False,
                    path=root / f"player_{p}" / f"graders_{g}" / f"{kind}.pkl",
                    log=lambda r, about=about: print(
                        json.dumps({**about, **r}), flush=True
                    ),
                )  # fmt: skip
    if not only or "report" in only:
        return report(cfg, root, runs, game.outcome_scale)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
