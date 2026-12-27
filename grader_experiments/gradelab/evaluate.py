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


def wrong_verdicts(pred, truth, noise, mark):
    """How often a grader passes a bad position or fails a good one.

    A position is good if its true expected outcome is above `mark`. Positions
    whose 95% replay interval covers the mark are left out and counted apart.
    """
    clear = np.abs(truth - mark) > 1.96 * np.sqrt(noise)
    good, passed = truth > mark, pred > mark

    def share(event, among):
        return float(event[among].mean()) if among.any() else None

    return dict(
        false_accept=share(passed, clear & ~good),
        false_reject=share(~passed, clear & good),
        clear_bad=int((clear & ~good).sum()),
        clear_good=int((clear & good).sum()),
        unclear=int((~clear).sum()),
    )


def error_table(pos, preds, edges, pass_mark="stage_mean"):
    """Rows of error per grader, truth and turn bin for one player and seed.

    `pass_mark` is a number (0.5 for a chance to win) or "stage_mean", the
    average true outcome among this player's positions in the same turn bin.
    """
    rows = []
    which = np.digitize(pos["turn"], edges) - 1
    for name, pred in preds.items():
        for truth in TRUTHS:
            if truth not in pos:
                continue
            if pass_mark == "stage_mean":
                n = np.bincount(which)
                mark = (np.bincount(which, pos[truth]) / np.maximum(n, 1))[which]
            else:
                mark = np.full(len(which), float(pass_mark))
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
                        **wrong_verdicts(pred[m], t, noise, mark[m]),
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


def mean_known(values):
    values = [v for v in values if v is not None]
    return float(np.mean(values)) if values else None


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
                false_accept=mean_known([r["false_accept"] for r in rs]),
                false_reject=mean_known([r["false_reject"] for r in rs]),
            )
        )
    return out


def summarise_gains(gains, rows):
    """`paired_gain` per grader and truth: seeds averaged, then over players.

    `share` is the gain as a part of the squared error of `position`, noise removed.
    """
    base, groups = {}, {}
    for r in rows:
        if r["grader"] == "position" and r["bin"] == "all":
            base.setdefault(r["truth"], []).append(r["rmse"] ** 2)
    for g in gains:
        by_player = groups.setdefault((g["grader"], g["truth"]), {})
        by_player.setdefault(g["player"], []).append(g["gain"])
    out = []
    for (grader, truth), by_player in groups.items():
        v = np.array([np.mean(x) for x in by_player.values()])
        n = len(v)
        half = T975[min(n - 2, 8)] * v.std(ddof=1) / np.sqrt(n) if n > 1 else None
        out.append(
            dict(
                grader=grader,
                truth=truth,
                gain=float(v.mean()),
                ci95=None if half is None else float(half),
                players_better=int((v > 0).sum()),
                players=n,
                share=float(v.mean() / np.mean(base[truth])),
            )
        )
    return out


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=1) + "\n")
