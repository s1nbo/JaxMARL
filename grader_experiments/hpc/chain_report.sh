#!/bin/bash
# When all jobs of hpc/chain.sbatch are done, on the login node, with the same configs:
#   bash hpc/chain_report.sh configs/overcooked_full.yaml configs/exploit_overcooked.yaml
# Needs no GPU. Packs the small result files into chain_results.tgz.
set -euo pipefail
graders="${1:?name the config of the graders}"
exploit="${2:?name the config of the training}"
source "../../${VENV:-venv-catan}/bin/activate"
export PYTHONPATH="$(cd .. && pwd)" JAX_PLATFORMS=cpu
python -m gradelab.run "$graders" report
python -m gradelab.run_exploit "$exploit" report
files=(hpc/log_chain_*.txt)
for config in "$graders" "$exploit"; do
    out="$(python -c "import sys, yaml; print(yaml.safe_load(open(sys.argv[1]))['out'])" "$config")"
    git rev-parse HEAD > "$out/commit.txt"
    files+=("$out"/{report.json,commit.txt} "$out"/*.png)
done
tar czf chain_results.tgz "${files[@]}"
echo "Results: $PWD/chain_results.tgz"
