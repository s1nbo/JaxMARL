"""Would another learning rate change how the memories compare?

    python -m gradelab.lr_check configs/catan_lr.yaml train [player=0]
    python -m gradelab.lr_check configs/catan_lr.yaml report

`graders_from` names the config of a finished `gradelab.run`. Its graders are the
ones at the usual learning rate; `train` adds graders at the rates in `lrs`, on the
same training games. The rate is chosen by the loss on new games that no grader was
trained on. The test positions are measured too, but must not be used to choose.
"""

import json
import pickle
import sys
from pathlib import Path

import jax
import numpy as np
import yaml

from gradelab import evaluate, graders
from gradelab.run import game_maker, get_policy, make_game, predict_positions


def new_game_loss(params, g_cfg, make_games, obs_dim, seed, n, batch, part=None):
    """{name: loss} on `n` new games, the same quantity that training minimises.

    `batch` decides which games are made. They are graded `part` at a time (default:
    all of them), which only saves memory.
    """
    part = part or batch

    @jax.jit
    def sums(games):
        out = {}
        for name in g_cfg["names"]:
            err = graders.predict(name, params, g_cfg, games, obs_dim)
            err = (err - games.outcome[:, None]) ** 2
            out[name] = (err * games.alive).sum()
        return out, games.alive.sum()

    total, steps = dict.fromkeys(g_cfg["names"], 0.0), 0
    for i in range(-(-n // batch)):
        key = jax.random.fold_in(jax.random.PRNGKey(seed), i)
        games = make_games(key, batch)
        for j in range(0, batch, part):
            some = jax.tree.map(lambda x: x[j : j + part], games)
            out, alive = jax.device_get(sums(some))
            total = {k: total[k] + float(v) for k, v in out.items()}
            steps += int(alive)
    return {k: v / steps for k, v in total.items()}


def train(cfg, from_cfg, players):
    game = make_game(from_cfg)
    root, source = Path(cfg["out"]), Path(from_cfg["out"])
    g_cfg = {**graders.DEFAULTS, **from_cfg["graders"], "names": cfg["names"]}
    for p in players:
        folder, d = source / f"player_{p}", root / f"player_{p}"
        d.mkdir(parents=True, exist_ok=True)
        make_games = game_maker(game, get_policy(game, from_cfg, p, folder))
        runs = {}
        for s in from_cfg["grader_seeds"]:
            old = pickle.loads((folder / f"graders_{s}.pkl").read_bytes())
            runs[g_cfg["lr"], s] = {n: old[n] for n in cfg["names"]}
        for s in cfg["grader_seeds"]:
            for lr in cfg["lrs"]:
                path = d / f"graders_{s}_lr_{lr}.pkl"
                if not path.exists():
                    print(json.dumps(dict(player=p, grader_seed=s, lr=lr)), flush=True)
                    new = graders.train_graders(
                        {**g_cfg, "lr": lr}, make_games, game.obs_dim, 1000 * p + s
                    )
                    tmp = path.with_suffix(".tmp")
                    tmp.write_bytes(pickle.dumps(jax.device_get(new)))
                    tmp.replace(path)
                runs[lr, s] = pickle.loads(path.read_bytes())
        data = pickle.loads((folder / "positions.pkl").read_bytes())
        pos, rows = data["rows"], []
        for (lr, s), params in runs.items():
            # far from the seeds of the training games and of the positions
            loss = new_game_loss(
                params, g_cfg, make_games, game.obs_dim, 2_000_000 + p,
                cfg["new_games"], g_cfg["games_per_round"],
            )  # fmt: skip
            preds = predict_positions(params, g_cfg, data, game.obs_dim)
            for name in cfg["names"]:
                pred = preds[name] * game.outcome_scale
                mse = {
                    t: float(np.mean((pred - pos[t]) ** 2 - pos[f"{t}_noise"]))
                    for t in evaluate.TRUTHS
                    if t in pos
                }
                rows.append(
                    dict(player=p, grader_seed=s, lr=lr, grader=name,
                         new_game_loss=loss[name], test_mse=mse)
                )  # fmt: skip
                print(json.dumps(rows[-1]), flush=True)
        evaluate.write_json(d / "rows.json", rows)


def interval(values):
    n = len(values)
    half = evaluate.T975[n - 2] * np.std(values, ddof=1) / np.sqrt(n) if n > 1 else None
    return dict(mean=float(np.mean(values)), ci95=None if half is None else float(half))


def report(cfg, from_cfg):
    root, players = Path(cfg["out"]), from_cfg["player_seeds"]
    rows = []
    for p in players:
        rows += json.loads((root / f"player_{p}" / "rows.json").read_text())
    usual = {**graders.DEFAULTS, **from_cfg["graders"]}["lr"]
    # only seeds trained at every rate, so that the rates are compared alike
    at = {(r["player"], r["grader_seed"], r["lr"], r["grader"]): r for r in rows}
    seeds = cfg["grader_seeds"]
    lrs = sorted([usual, *cfg["lrs"]])

    def by_player(lr, name, get):
        return [np.mean([get(at[p, s, lr, name]) for s in seeds]) for p in players]

    table, chosen = [], {}
    for name in cfg["names"]:
        losses = {lr: by_player(lr, name, lambda r: r["new_game_loss"]) for lr in lrs}
        chosen[name] = min(lrs, key=lambda lr: np.mean(losses[lr]))
        for lr in lrs:
            table.append(
                dict(
                    grader=name,
                    lr=lr,
                    chosen=lr == chosen[name],
                    new_game_loss=interval(losses[lr]),
                    # below zero: better than the usual rate, for the same players
                    minus_usual=interval(np.subtract(losses[lr], losses[usual])),
                )
            )
    first, second = cfg["names"]
    compare = {}
    for label, pick in (("usual", dict.fromkeys(cfg["names"], usual)), ("chosen", chosen)):  # fmt: skip
        compare[label] = dict(lr=pick)
        for truth in rows[0]["test_mse"]:
            a, b = (
                by_player(pick[n], n, lambda r: r["test_mse"][truth])
                for n in (first, second)
            )
            drop = np.subtract(a, b)
            compare[label][truth] = dict(
                rmse={first: interval(np.sqrt(a)), second: interval(np.sqrt(b))},
                drop_in_squared_error=interval(drop),
                players_better=int((drop > 0).sum()),
            )
    result = dict(config=cfg, rates=table, compare=compare, rows=rows)
    evaluate.write_json(root / "report.json", result)
    print(json.dumps(dict(rates=table, compare=compare), indent=1))
    return result


def main(config_path, only=()):
    cfg = yaml.safe_load(Path(config_path).read_text())
    from_cfg = yaml.safe_load(Path(cfg["graders_from"]).read_text())
    picked = [int(a.removeprefix("player=")) for a in only if a.startswith("player=")]
    stages = [a for a in only if not a.startswith("player=")]
    if set(picked) - set(from_cfg["player_seeds"]):
        raise ValueError(f"Unknown player in {picked}")
    if stages not in (["train"], ["report"]) or (picked and stages != ["train"]):
        raise ValueError("name one stage: train [player=N], or report")
    if stages == ["train"]:
        train(cfg, from_cfg, picked or from_cfg["player_seeds"])
    else:
        report(cfg, from_cfg)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
