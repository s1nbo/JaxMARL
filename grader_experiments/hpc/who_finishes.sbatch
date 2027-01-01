#!/bin/bash
# Who finishes the game: measures finished players once more, one job per player. No training.
# From grader_experiments: bash hpc/submit_who_finishes.sh. By hand:
#   sbatch -p PARTITION --gres=gpu:TYPE:1 --time=... hpc/who_finishes.sbatch
# Submit it again to continue after a stop: every finished part is saved. The report needs
# only runs/who_finishes/*/player_*.json and is made on any machine.
#SBATCH --job-name=whofinishes
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=4:00:00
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
python -u -m gradelab.who_finishes configs/who_finishes.yaml "player=$SLURM_ARRAY_TASK_ID"
date
