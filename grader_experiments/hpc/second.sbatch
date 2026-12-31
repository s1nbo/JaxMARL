#!/bin/bash
# One job per player: scores finished players with graders trained on other games.
#   sbatch -p PARTITION --gres=gpu:TYPE:1 hpc/second.sbatch configs/second_catan.yaml ...
# Several configs run one after the other. Finished ones are skipped, so submit it again
# to continue. Then, on any machine: python -m gradelab.run_second CONFIG report
#SBATCH --job-name=second
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=03:00:00
#SBATCH --array=0-4
#SBATCH --output=hpc/log_%x_%A_%a.txt
set -euo pipefail
: "${1:?name a config, such as configs/second_catan.yaml}"
source "../../${VENV:-venv-catan}/bin/activate"
export PYTHONPATH="$(cd .. && pwd)"  # the code next to this script, not another clone
nvidia-smi
git rev-parse HEAD
python -c "import jax; d = jax.devices(); print(d); assert d[0].platform == '${PLATFORM:-gpu}'"
for config in "$@"; do
    date
    python -u -m gradelab.run_second "$config" "player=$SLURM_ARRAY_TASK_ID"
done
date
