#!/bin/bash
# One job per player: graders on up to 4 million games, then players trained on them.
#   sbatch -p PARTITION --gres=gpu:TYPE:1 hpc/amount.sbatch configs/amount_catan.yaml
# Finished stages are skipped and training goes on from the last save, so submit it again
# to continue. Then, on any machine: python -m gradelab.run_amount CONFIG report
#SBATCH --job-name=amount
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --array=0-4
#SBATCH --output=hpc/log_%x_%A_%a.txt
set -euo pipefail
: "${1:?name a config, such as configs/amount_catan.yaml}"
source "../../${VENV:-venv-catan}/bin/activate"
export PYTHONPATH="$(cd .. && pwd)"  # the code next to this script, not another clone
nvidia-smi
git rev-parse HEAD
python -c "import jax; d = jax.devices(); print(d); assert d[0].platform == '${PLATFORM:-gpu}'"
date
python -u -m gradelab.run_amount "$1" "player=$SLURM_ARRAY_TASK_ID"
date
