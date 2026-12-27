#!/bin/bash
# From grader_experiments: sbatch hpc/graders.sbatch configs/catan_s5.yaml [more configs]
# Trains the graders still missing, one job per player. Submit it again to continue
# after a stop: every finished grader seed is kept. Then hpc/graders_report.sbatch.
# If the queue for an A100 is long: sbatch --gres=gpu:tesla:1 hpc/graders.sbatch ...
#SBATCH --job-name=graders
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=24:00:00
#SBATCH --array=0-4
#SBATCH --output=hpc/log_%x_%A_%a.txt
set -euo pipefail
: "${1:?name a config, such as configs/catan_s5.yaml}"
source ../../venv-catan/bin/activate
# The environment may point to another clone; use the code next to this script
export PYTHONPATH="$(cd .. && pwd)"
nvidia-smi
git rev-parse HEAD
python - <<'PY'
import os, jax, jaxmarl
print(jax.devices(), jaxmarl.__file__)
assert jax.devices()[0].platform == "gpu"
assert jaxmarl.__file__.startswith(os.environ["PYTHONPATH"] + "/")
PY
for config in "$@"; do
    echo "== $config player $SLURM_ARRAY_TASK_ID"
    python -u -m gradelab.run "$config" graders "player=$SLURM_ARRAY_TASK_ID"
done
