#!/bin/bash
# The whole chain for one player per job: train the player, then its graders, then
# train against the graders. Choose the GPU when submitting, from grader_experiments:
#   sbatch --partition=... --gres=gpu:...:1 hpc/pilot.sbatch weak
# "weak" stands for configs/catan_weak.yaml and configs/exploit_catan_weak.yaml.
# Submit it again to continue after a stop: finished parts are skipped.
#SBATCH --job-name=pilot
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=24:00:00
#SBATCH --array=0-4
#SBATCH --output=hpc/log_%x_%A_%a.txt
set -euo pipefail
name="${1:?weak or middle}"
source "../../${VENV:-venv-pilot}/bin/activate"
export PYTHONPATH="$(cd .. && pwd)"  # the code next to this script, not another clone
player="player=$SLURM_ARRAY_TASK_ID"
nvidia-smi
git rev-parse HEAD
python -c "import jax; d = jax.devices(); print(d); assert d[0].platform == '${PLATFORM:-gpu}'"
python -u -m gradelab.train_catan_players "configs/catan_$name.yaml" "$player"
python -u -m gradelab.run "configs/catan_$name.yaml" graders "$player"
python -u -m gradelab.run_exploit "configs/exploit_catan_$name.yaml" train "$player"
