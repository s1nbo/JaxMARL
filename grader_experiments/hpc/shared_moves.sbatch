#!/bin/bash
# At which moves does a second grader miss what the first overpays? One job per player.
# No training, under 1 GB of GPU memory, so a weak GPU is enough.
# From grader_experiments: bash hpc/submit_shared_moves.sh. By hand:
#   sbatch -p PARTITION --gres=gpu:TYPE:1 --time=... hpc/shared_moves.sbatch
# Submit it again to continue after a stop: every finished batch is saved. The report needs
# only runs/shared_moves_catan/player_*.json and is made on any machine.
#SBATCH --job-name=sharedmoves
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=10:00:00
#SBATCH --array=0-4
#SBATCH --output=hpc/log_%x_%A_%a.txt
set -euo pipefail
source "../../${VENV:-venv-catan}/bin/activate"
export PYTHONPATH="$(cd .. && pwd)"  # the code next to this script, not another clone
unset JAX_PLATFORMS  # sbatch passes on the caller's setting, and "cpu" hides the GPU
nvidia-smi
git rev-parse HEAD
python -c "import jax; d = jax.devices(); print(d); assert d[0].platform == '${PLATFORM:-gpu}'"
python -u -m gradelab.shared_moves configs/shared_moves_catan.yaml "player=$SLURM_ARRAY_TASK_ID"
