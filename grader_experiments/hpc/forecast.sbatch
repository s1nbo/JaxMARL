#!/bin/bash
# One job per player, for the stages named after the config. In this order:
#   sbatch -p PARTITION --gres=gpu:TYPE:1 hpc/forecast.sbatch configs/forecast_catan.yaml graders checks
#   ... `notice` in the same way, then write and commit the forecast, see the README ...
#   sbatch -p PARTITION --gres=gpu:TYPE:1 hpc/forecast.sbatch configs/forecast_catan.yaml train measure
# Submit the same line again to continue after a stop. Checks and trainings go on where
# they were, a player's eight graders are trained in one go.
#SBATCH --job-name=forecast
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --array=0-4
#SBATCH --output=hpc/log_%x_%A_%a.txt
set -euo pipefail
config="${1:?name a config, such as configs/forecast_catan.yaml}"
: "${2:?name the stages, such as: graders checks}"
source "../../${VENV:-venv-catan}/bin/activate"
export PYTHONPATH="$(cd .. && pwd)"  # the code next to this script, not another clone
nvidia-smi
git rev-parse HEAD
python -c "import jax; d = jax.devices(); print(d); assert d[0].platform == '${PLATFORM:-gpu}'"
python -u -m gradelab.run_forecast "$config" "${@:2}" "player=$SLURM_ARRAY_TASK_ID"
