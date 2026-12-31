#!/bin/bash
# Times only: how long do millions of games take on this GPU? About 10 minutes.
#SBATCH --job-name=timing
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:40:00
#SBATCH --output=hpc/log_%x_%A.txt
set -euo pipefail
source "../../${VENV:-venv-catan}/bin/activate"
export PYTHONPATH="$(cd .. && pwd)"  # the code next to this script, not another clone
nvidia-smi
git rev-parse HEAD
python -u -m gradelab.time_many_games configs/catan_s5.yaml 2048x8/4 2048x8/16 1024x8/4
