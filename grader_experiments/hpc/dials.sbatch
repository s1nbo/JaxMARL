#!/bin/bash
# One version of the game with one player per task; see gradelab/run_dials.py.
# Submitted by hpc/submit_dials.sh, which picks the GPU, the tasks and the time:
#   sbatch ... --array=5,10 hpc/dials.sbatch configs/dials_catan.yaml pilot
# Submit it again to continue: finished parts are skipped.
#SBATCH --job-name=dials
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=hpc/log_%x_%A_%a.txt
set -euo pipefail
: "${1:?name a config, such as configs/dials_catan.yaml}"
source "../../${VENV:-venv-catan}/bin/activate"
export PYTHONPATH="$(cd .. && pwd)"  # the code next to this script, not another clone
nvidia-smi
git rev-parse HEAD
python - <<'PY'
import os, distrax, jax, jaxmarl
print(jax.devices(), jaxmarl.__file__)
assert jax.devices()[0].platform == os.environ.get("PLATFORM", "gpu")
assert jaxmarl.__file__.startswith(os.environ["PYTHONPATH"] + "/")
PY
date
python -u -m gradelab.run_dials "$@" "task=$SLURM_ARRAY_TASK_ID"
date
