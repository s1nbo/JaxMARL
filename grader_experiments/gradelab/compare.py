"""Compare graders, each at its best learning rate.

    python -m gradelab.compare configs/catan_transformer.yaml measure [player=0]
    python -m gradelab.compare configs/catan_transformer.yaml report [runs/catan_lr ...]

Needs the graders and positions of `gradelab.run` for the same config. `measure` takes
every grader in `names`, at every rate given there (name@rate). `report` picks for each
kind of grader the rate with the lowest loss on new games that no grader was trained
on, and compares the kinds at those rates. The test positions are never used to choose.

Folders after `report` add the rows of `gradelab.lr_check` runs on the same players:
the GRU and S5 at other rates. Both measure on the same new games and positions.
"""

import json
import pickle
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import yaml

from gradelab import evaluate, graders
from gradelab.lr_check import interval, new_game_loss
from gradelab.run import game_maker, get_policy, make_game, predict_positions


def settings(cfg):
    return {**graders.DEFAULTS, **cfg["graders"]}


def measure(cfg, players):
    game, g_cfg, root = make_game(cfg), settings(cfg), Path(cfg["out"])
    for p in players:
        d = root / f"player_{p}"
        make_games = game_maker(game, get_policy(game, cfg, p, d))
        data = pickle.loads((d / "positions.pkl").read_bytes())
        pos, rows = data["rows"], []
        for s in cfg["grader_seeds"]:
            params = pickle.loads((d / f"graders_{s}.pkl").read_bytes())
            # the seed of lr_check, so that its rows can be joined to these
            loss = new_game_loss(
                params, g_cfg, make_games, game.obs_dim, 2_000_000 + p,
                cfg["compare"]["new_games"], g_cfg["games_per_round"], part=64,
            )  # fmt: skip
            preds = predict_positions(params, g_cfg, data, game.obs_dim)
            for name in g_cfg["names"]:
                kind, lr = graders.split_rate(name, g_cfg["lr"])
                pred = preds[name] * game.outcome_scale
                mse = {
                    t: float(np.mean((pred - pos[t]) ** 2 - pos[f"{t}_noise"]))
                    for t in evaluate.TRUTHS
                    if t in pos
                }
                rows.append(
                    dict(player=p, grader_seed=s, lr=lr, grader=kind,
                         new_game_loss=loss[name], test_mse=mse)
                )  # fmt: skip
                print(json.dumps(rows[-1]), flush=True)
        evaluate.write_json(d / "compare_rows.json", rows)


def verdict(drop):
    """What the rule fixed before the run says about a drop in squared error."""
    if drop["ci95"] is None or abs(drop["mean"]) <= drop["ci95"]:
        return "no clear difference"
    return "second is better" if drop["mean"] > 0 else "first is better"


def report(cfg, folders=()):
    root, players, seeds = Path(cfg["out"]), cfg["player_seeds"], cfg["grader_seeds"]
    at = {}
    # own rows last, so that they win where a grader was measured twice
    paths = [Path(f) / f"player_{p}" / "rows.json" for f in folders for p in players]
    for path in paths + [root / f"player_{p}" / "compare_rows.json" for p in players]:
        for r in json.loads(path.read_text()):
            at[r["grader"], r["lr"], r["player"], r["grader_seed"]] = r

    def by_player(kind, lr, get):
        return [np.mean([get(at[kind, lr, p, s]) for s in seeds]) for p in players]

    table, chosen, left_out = [], {}, []
    for kind in dict.fromkeys(k[0] for k in at):
        rates = sorted({k[1] for k in at if k[0] == kind})
        whole = [lr for lr in rates
                 if all((kind, lr, p, s) in at for p in players for s in seeds)]  # fmt: skip
        left_out += [dict(grader=kind, lr=lr) for lr in rates if lr not in whole]
        if not whole:
            continue
        losses = {lr: by_player(kind, lr, lambda r: r["new_game_loss"]) for lr in whole}
        best = chosen[kind] = min(whole, key=lambda lr: np.mean(losses[lr]))
        for lr in whole:
            table.append(
                dict(
                    grader=kind,
                    lr=lr,
                    chosen=lr == best,
                    new_game_loss=interval(losses[lr]),
                    minus_best=interval(np.subtract(losses[lr], losses[best])),
                    rmse={
                        t: float(np.sqrt(max(np.mean(
                            by_player(kind, lr, lambda r: r["test_mse"][t])), 0)))
                        for t in at[kind, lr, players[0], seeds[0]]["test_mse"]
                    },
                )
            )  # fmt: skip
    pairs = []
    for a, b in combinations(chosen, 2):
        for truth in at[a, chosen[a], players[0], seeds[0]]["test_mse"]:
            x, y = (
                by_player(k, chosen[k], lambda r: r["test_mse"][truth]) for k in (a, b)
            )
            drop = np.subtract(x, y)
            pairs.append(
                dict(
                    first=a,
                    second=b,
                    truth=truth,
                    main=truth == cfg["compare"]["truth"],
                    drop_in_squared_error=interval(drop),
                    players_better=int((drop > 0).sum()),
                    verdict=verdict(interval(drop)),
                )
            )
    result = dict(
        config=cfg,
        folders=[str(f) for f in folders],
        rates=table,
        pairs=pairs,
        rates_without_all_seeds=left_out,
        rows=list(at.values()),
    )
    evaluate.write_json(root / "compare.json", result)

    def show(i):
        return f"{i['mean']:.5f}" + ("" if i["ci95"] is None else f" ±{i['ci95']:.5f}")

    for r in table:
        rmse = ", ".join(f"{t} {v:.4f}" for t, v in r["rmse"].items())
        print(
            f"{r['grader']:20s} {r['lr']:<7g} loss {show(r['new_game_loss'])}"
            f"  rmse {rmse}{'  <- chosen' if r['chosen'] else ''}"
        )
    for r in pairs:
        if r["main"]:
            print(
                f"{r['first']} -> {r['second']}: drop "
                f"{show(r['drop_in_squared_error'])}, {r['players_better']} of "
                f"{len(players)} players, {r['verdict']}"
            )
    for r in left_out:
        print(f"left out, not trained with every seed: {r['grader']} at {r['lr']:g}")
    return result


def main(config_path, args=()):
    cfg = yaml.safe_load(Path(config_path).read_text())
    stage, *rest = args or [None]
    if stage == "measure":
        picked = [int(a.removeprefix("player=")) for a in rest]
        if set(picked) - set(cfg["player_seeds"]):
            raise ValueError(f"Unknown player in {picked}")
        measure(cfg, picked or cfg["player_seeds"])
    elif stage == "report":
        report(cfg, rest)
    else:
        raise ValueError("name a stage: measure [player=N], or report [folders]")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
