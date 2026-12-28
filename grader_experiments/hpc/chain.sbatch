#!/bin/bash
# The whole experiment for one player per job: train the player, its positions and
# graders, then train against the graders. Choose the GPU when submitting, from
# grader_experiments:
#   sbatch -p PARTITION --gres=gpu:TYPE:1 hpc/chain.sbatch configs/overcooked_full.yaml configs/exploit_overcooked.yaml
# Submit it again to continue after a stop: finished parts are skipped.
# The job that finishes last makes both reports.
#SBATCH --job-name=chain
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --array=0-4
#SBATCH --output=hpc/log_%x_%A_%a.txt
set -euo pipefail
graders="${1:?name the config of the graders, such as configs/overcooked_full.yaml}"
exploit="${2:?name the config of the training, such as configs/exploit_overcooked.yaml}"
source "../../${VENV:-venv-catan}/bin/activate"
export PYTHONPATH="$(cd .. && pwd)"  # the code next to this script, not another clone
player="player=$SLURM_ARRAY_TASK_ID"
nvidia-smi
git rev-parse HEAD
python - <<'PY'
import os, jax, jaxmarl
print(jax.devices(), jaxmarl.__file__)
assert jax.devices()[0].platform == os.environ.get("PLATFORM", "gpu")
assert jaxmarl.__file__.startswith(os.environ["PYTHONPATH"] + "/")
PY
date
python -u -m gradelab.run "$graders" player positions graders "$player"
date
python -u -m gradelab.run_exploit "$exploit" train "$player"
date
folder() { python -c "import sys, yaml; print(yaml.safe_load(open(sys.argv[1]))['out'])" "$1"; }
name="$(basename "$exploit" .yaml)"
if bash hpc/last_one.sh "$(folder "$exploit")" "$name"; then
    for config in "$graders" "$exploit"; do
        git rev-parse HEAD > "$(folder "$config")/commit.txt"
    done
    python -u -m gradelab.run_exploit "$exploit" report
    python -u -m gradelab.run "$graders" report
    touch "$(folder "$exploit")/finished_$name/reports_made"
fi
date
