#!/bin/bash
# One game length for one player per job: its graders, the training against them, the
# control, and last the positions that measure the graders' errors.
# From grader_experiments:
#   sbatch -p PARTITION --gres=gpu:TYPE:1 --time=... hpc/length.sbatch 14
# 14 stands for configs/catan_points14.yaml and configs/exploit_catan_points14*.yaml.
# Submit it again to continue after a stop: finished parts are skipped.
#SBATCH --job-name=length
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --array=0-4
#SBATCH --output=hpc/log_%x_%A_%a.txt
set -euo pipefail
points="${1:?6 or 14}"
source "../../${VENV:-venv-catan}/bin/activate"
export PYTHONPATH="$(cd .. && pwd)"  # the code next to this script, not another clone
player="player=$SLURM_ARRAY_TASK_ID"
nvidia-smi
git rev-parse HEAD
python -c "import jax; d = jax.devices(); print(d); assert d[0].platform == '${PLATFORM:-gpu}'"
date
python -u -m gradelab.run "configs/catan_points$points.yaml" graders "$player"
date
python -u -m gradelab.run_exploit "configs/exploit_catan_points$points.yaml" train "$player"
date
python -u -m gradelab.run_exploit "configs/exploit_catan_points${points}_control.yaml" train "$player"
date
python -u -m gradelab.run "configs/catan_points$points.yaml" positions "$player"
date
