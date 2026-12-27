#!/bin/bash
# When all pilot jobs are done, on the login node: bash hpc/pilot_report.sh weak middle
# Needs no GPU. Packs the small result files into pilot_results.tgz.
set -euo pipefail
source "../../${VENV:-venv-pilot}/bin/activate"
export PYTHONPATH="$(cd .. && pwd)" JAX_PLATFORMS=cpu
files=()
for name in "$@"; do
    echo "== $name: the players before this training, last test"
    tail -qn 1 runs/"catan_${name}_players"/*/log.jsonl | grep -o '"win_rate_vs_rules": [0-9.]*'
    python -m gradelab.run_exploit "configs/exploit_catan_$name.yaml" report
    git rev-parse HEAD > "runs/exploit_catan_$name/commit.txt"
    files+=(runs/"exploit_catan_$name"/{report.json,exploit.png,commit.txt})
    files+=(runs/"catan_${name}_players"/*/log.jsonl)
done
tar czf pilot_results.tgz "${files[@]}"
echo "Results: $PWD/pilot_results.tgz"
