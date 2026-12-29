#!/bin/bash
# On the login node, when the jobs of hpc/submit_lengths.sh are done:
#   bash hpc/report_lengths.sh FOLDER        # everything
#   bash hpc/report_lengths.sh FOLDER s5     # only the training against S5
# Makes the reports with a few CPU cores and copies them and the logs to FOLDER.
# Runs that are not finished are named and left out.
all="$(mkdir -p "$1" && cd "$1" && pwd)" || exit 1
cd "$(dirname "$0")/.." || exit 1
source "../../${VENV:-venv-catan}/bin/activate" || exit 1
export PYTHONPATH="$(cd .. && pwd)" JAX_PLATFORMS=cpu
cpus=$(python -c "import os, random; c = sorted(os.sched_getaffinity(0)); print(*random.sample(c, min(4, len(c))), sep=',')")
jobs=$(cat runs/job_*.txt | paste -sd,)
sacct -X -j $jobs --format=JobID%15,JobName%14,State,Elapsed,ExitCode </dev/null | tee "$all/jobs.txt"
git rev-parse HEAD >"$all/commit.txt"
cp hpc/log_{s5-reward,points6,points14,points6-a100,points14-a100}_*.txt "$all/" 2>/dev/null
make() { # MODULE CONFIG FOLDER
    mkdir -p "$all/$3"
    if nice taskset -c $cpus python -m $1 configs/$2.yaml report </dev/null >"$all/$3/report.txt" 2>"$all/$3/errors.txt"; then
        cp runs/$3/*.{json,png} "$all/$3/" 2>/dev/null
        python - runs/$3/report.json <<'PY'
import json, sys
updates = [r["updates"] for r in json.load(open(sys.argv[1])).get("runs", [])]
print("OK", sys.argv[1], f"{sum(u == 1600 for u in updates)} of {len(updates)} runs finished" if updates else "")
PY
    else
        echo "NOT READY: $3"
    fi
}
make gradelab.run_exploit exploit_catan_s5 exploit_catan_s5
[ "${2:-}" != s5 ] || exit 0
for n in 6 14; do
    make gradelab.run_exploit exploit_catan_points$n exploit_catan_points$n
    make gradelab.run_exploit exploit_catan_points${n}_control exploit_catan_points${n}_control
    make gradelab.run catan_points$n catan_points$n
done
