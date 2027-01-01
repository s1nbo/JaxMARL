#!/bin/bash
# Later moments graded too: trains and measures new Catan players, one job per player.
# From grader_experiments: bash hpc/submit_late_grading.sh. By hand:
#   sbatch -p PARTITION --gres=gpu:TYPE:1 --time=... hpc/late_grading.sbatch
# Submit it again to continue after a stop: trainings are saved every 400 updates. The report
# needs only runs/late_grading_catan/*/player_*.json and is made on any machine.
#SBATCH --job-name=lategrading
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=5:00:00
#SBATCH --array=0-4
#SBATCH --output=hpc/log_%x_%A_%a.txt
set -euo pipefail
source "../../${VENV:-venv-catan}/bin/activate"
export PYTHONPATH="$(cd .. && pwd)"  # the code next to this script, not another clone
unset JAX_PLATFORMS  # sbatch passes on the caller's setting, and "cpu" hides the GPU
nvidia-smi
git rev-parse HEAD
python -c "import jax; d = jax.devices(); print(d); assert d[0].platform == '${PLATFORM:-gpu}'"
date
python -u -m gradelab.late_grading configs/late_grading_catan.yaml "player=$SLURM_ARRAY_TASK_ID"
date
