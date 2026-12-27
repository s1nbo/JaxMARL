#!/bin/bash
# Trains one player with memory and tests whether its memory matters.
# Choose the GPU when submitting, from grader_experiments:
#   sbatch -p PARTITION --gres=gpu:TYPE:1 hpc/memory_player.sbatch configs/hanabi_s5_player.yaml
# Submit it again to continue after a stop: the player is saved every 50 updates.
#SBATCH --job-name=s5-player
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --output=hpc/log_%x_%j.txt
set -euo pipefail
config="${1:?name a config, such as configs/hanabi_s5_player.yaml}"
source "../../${VENV:-venv-catan}/bin/activate"
export PYTHONPATH="$(cd .. && pwd)"  # the code next to this script, not another clone
nvidia-smi
git rev-parse HEAD
python -c "import jax; d = jax.devices(); print(d); assert d[0].platform == '${PLATFORM:-gpu}'"
python -u -m gradelab.erase_memory "$config"
