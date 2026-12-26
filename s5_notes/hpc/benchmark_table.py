"""Pool the finished benchmark runs: python benchmark_table.py [RESULTS_DIR]

Prints one row per algorithm, task and memory, with the number of seeds found. "best" is
the best update of each seed (the paper's score) and "last 10%" the average over the
last tenth of training. Both are the mean over seeds and a 95% bootstrap interval.
"""

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def interval(x, rng):
    means = rng.choice(x, (10_000, len(x))).mean(1)
    low, high = np.percentile(means, [2.5, 97.5])
    return f"{x.mean():.3f} [{low:.3f}, {high:.3f}]"


root = Path(sys.argv[1] if len(sys.argv) > 1 else "results/benchmark/full")
runs = defaultdict(dict)
for path in sorted(root.rglob("*_returns.npy")):
    task, rnn, run = path.relative_to(root).parts[:3]
    seed = run.split("_")[0]
    if seed in runs[task, rnn]:
        sys.exit(f"{task} {rnn} has two runs of {seed}, move one away")
    runs[task, rnn][seed] = np.load(path)  # (seeds, updates)

print("| Task | Memory | Seeds | Best | Last 10% |")
print("|---|---|---|---|---|")
for (task, rnn), parts in sorted(runs.items()):
    returns = np.concatenate(list(parts.values()))
    rng = np.random.default_rng(0)
    best = np.nanmax(returns, axis=1)
    last = np.nanmean(returns[:, -max(1, returns.shape[1] // 10) :], axis=1)
    cells = [task, rnn, str(len(best)), interval(best, rng), interval(last, rng)]
    print("| " + " | ".join(cells) + " |")
