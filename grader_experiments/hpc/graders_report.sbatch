#!/bin/bash
# After all jobs of hpc/graders.sbatch: sbatch hpc/graders_report.sbatch <same configs>
# Needs each player's positions.pkl. Holds those of all players in memory at once.
#SBATCH --job-name=graders-report
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=hpc/log_%x_%j.txt
set -euo pipefail
: "${1:?name a config, such as configs/catan_s5.yaml}"
source ../../venv-catan/bin/activate
export PYTHONPATH="$(cd .. && pwd)"
git rev-parse HEAD
for config in "$@"; do
    echo "== $config"
    python -u -m gradelab.run "$config" report
done
