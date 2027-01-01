#!/bin/bash
# Real results without later grading: trains and measures the control of
# configs/real_results_catan.yaml, one job per player. Submitted by hpc/submit_real_results.sh.
# Submit it again to continue after a stop: trainings are saved every 400 updates. The report
# needs only runs/real_results_catan/player_*.json and is made on any machine.
#SBATCH --job-name=realresults
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=4:00:00
#SBATCH --array=0-4
#SBATCH --output=hpc/log_%x_%A_%a.txt
set -euo pipefail
source "../../${VENV:-venv-catan}/bin/activate"
export PYTHONPATH="$(cd .. && pwd)"  # the code next to this script, not another copy
unset JAX_PLATFORMS  # sbatch passes on the caller's setting, and "cpu" hides the GPU
nvidia-smi
cat ../COMMIT
python - <<'PY'
import os, jax, jaxmarl
print(jax.devices(), jaxmarl.__file__)
assert jax.devices()[0].platform == os.environ.get("PLATFORM", "gpu")
assert jaxmarl.__file__.startswith(os.environ["PYTHONPATH"] + "/")
PY
date
python -u -m gradelab.real_results configs/real_results_catan.yaml "player=$SLURM_ARRAY_TASK_ID"
date
