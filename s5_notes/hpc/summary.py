"""Print the paper's score for finished runs: python summary.py RUN_DIR [RUN_DIR ...]

The score (MMER) is the mean episode return of each update, maximised over updates.
Repeat Previous: random play is -0.5 and perfect play is 1.
"""

import sys
from pathlib import Path

import numpy as np

for run_dir in sys.argv[1:]:
    for path in sorted(Path(run_dir).rglob("*_returns.npy")):
        returns = np.load(path)  # (seeds, updates)
        best = np.nanmax(returns, axis=1)
        print(path)
        print(f"  {returns.shape[0]} seeds, {returns.shape[1]} updates")
        print(f"  best update: {best.mean():.3f} +/- {best.std():.3f}", best.round(3))
        print("  last update:", returns[:, -1].round(3))
