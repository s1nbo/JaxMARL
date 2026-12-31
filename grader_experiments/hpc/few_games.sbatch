#!/bin/bash
# One job per player: graders on few games and players trained on them, all repeats.
#   sbatch -p PARTITION --gres=gpu:TYPE:1 hpc/few_games.sbatch configs/few_overcooked.yaml
# Finished stages are skipped, so submitting it again continues. hpc/submit_few_games.sh
# does both games. Then, on any machine: python -m gradelab.few_games CONFIG report
#SBATCH --job-name=few
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=8:00:00
#SBATCH --array=0-4
#SBATCH --output=hpc/log_%x_%A_%a.txt
set -euo pipefail
: "${1:?name a config, such as configs/few_overcooked.yaml}"
source "../../${VENV:-venv-catan}/bin/activate"
export PYTHONPATH="$(cd .. && pwd)"  # the code next to this script, not another clone
unset JAX_PLATFORMS  # a CPU setting of the submitting shell must not get here
nvidia-smi
git rev-parse HEAD
python -c "import jax; d = jax.devices(); print(d); assert d[0].platform == '${PLATFORM:-gpu}'"
date
python -u -m gradelab.few_games "$1" "player=$SLURM_ARRAY_TASK_ID"
date
