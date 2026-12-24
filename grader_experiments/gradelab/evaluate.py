"""Join predictions with the true outcomes and measure each grader's error."""

import json
from pathlib import Path

import numpy as np

TRUTHS = ("hands", "view", "hints")


def bins_by_turn(turn, n_bins):
    """Edges with roughly equal numbers of positions in each bin."""
    edges = np.unique(np.quantile(turn, np.linspace(0, 1, n_bins + 1)).astype(int))
    edges[-1] = turn.max() + 1
    return edges


def rmse(pred, truth, noise):
    """Root mean squared error, with the average replay noise taken out."""
    return float(np.sqrt(max(np.mean((pred - truth) ** 2 - noise), 0.0)))


def error_table(pos, preds, edges):
    """Rows of error per grader, truth and turn bin for one player and seed."""
    rows = []
    which = np.digitize(pos["turn"], edges) - 1
    for name, pred in preds.items():
        for truth in TRUTHS:
            if truth not in pos:
                continue
            for b in [-1, *range(len(edges) - 1)]:
                m = np.ones_like(which, bool) if b < 0 else which == b
                if not m.any():
                    continue
                t, noise = pos[truth][m], pos[f"{truth}_noise"][m]
                rows.append(
                    dict(
                        grader=name,
                        truth=truth,
                        bin="all" if b < 0 else f"{edges[b]}-{edges[b + 1] - 1}",
                        mean_turn=float(pos["turn"][m].mean()),
                        positions=int(m.sum()),
                        rmse=rmse(pred[m], t, noise),
                        bias=float(np.mean(pred[m] - t)),
                    )
                )
    return rows


def paired_gain(pos, better, worse, truth, rng, n_boot=2000):
    """Drop in mean squared error from `worse` to `better` on the same positions.

    Replay noise cancels. Each position comes from its own game, so positions
    can be resampled one by one for the 95% interval.
    """
    d = (worse - pos[truth]) ** 2 - (better - pos[truth]) ** 2
    boot = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(1)
    low, high = np.quantile(boot, [0.025, 0.975])
    return dict(gain=float(d.mean()), low=float(low), high=float(high))


# 97.5% point of Student's t for 1 to 9 degrees of freedom
T975 = [12.71, 4.30, 3.18, 2.78, 2.57, 2.45, 2.36, 2.31, 2.26]


def summarise(rows):
    """Average over grader seeds within a player, then over players.

    Players are the independent runs, so the interval is over players when
    there are at least two; with one player it is over grader seeds only.
    """
    groups = {}
    for r in rows:
        groups.setdefault((r["grader"], r["truth"], r["bin"]), []).append(r)
    out = []
    for (grader, truth, b), rs in groups.items():
        by_player = {}
        for r in rs:
            by_player.setdefault(r["player"], []).append(r["rmse"])
        over = "players" if len(by_player) > 1 else "grader seeds"
        vals = (
            [np.mean(v) for v in by_player.values()]
            if len(by_player) > 1
            else list(by_player.values())[0]
        )
        n = len(vals)
        half = (
            T975[min(n - 2, 8)] * np.std(vals, ddof=1) / np.sqrt(n) if n > 1 else None
        )
        out.append(
            dict(
                grader=grader,
                truth=truth,
                bin=b,
                mean_turn=float(np.mean([r["mean_turn"] for r in rs])),
                rmse=float(np.mean(vals)),
                ci95=None if half is None else float(half),
                n=n,
                interval_over=over,
                bias=float(np.mean([r["bias"] for r in rs])),
            )
        )
    return out


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=1) + "\n")
