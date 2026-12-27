#!/bin/bash
# Trains and measures the transformer graders, one job per player. First, once:
#   bash hpc/transformer_inputs.sh ../../jaxmarl_s5/grader_experiments/runs
# Choose the GPU when submitting, from grader_experiments:
#   sbatch -p PARTITION --gres=gpu:TYPE:1 hpc/transformer.sbatch configs/hanabi_transformer.yaml configs/catan_transformer.yaml
# Submit it again to continue after a stop: every finished grader seed is kept.
#SBATCH --job-name=transformer
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=14:00:00
#SBATCH --array=0-4
#SBATCH --output=hpc/log_%x_%A_%a.txt
set -euo pipefail
: "${1:?name a config, such as configs/catan_transformer.yaml}"
source "../../${VENV:-venv-catan}/bin/activate"
export PYTHONPATH="$(cd .. && pwd)"  # the code next to this script, not another clone
nvidia-smi
git rev-parse HEAD
python - <<'PY'
import os, jax, jaxmarl
print(jax.devices(), jaxmarl.__file__)
assert jax.devices()[0].platform == os.environ.get("PLATFORM", "gpu")
assert jaxmarl.__file__.startswith(os.environ["PYTHONPATH"] + "/")
PY
for config in "$@"; do
    echo "== $config player $SLURM_ARRAY_TASK_ID"
    date
    python -u -m gradelab.run "$config" graders "player=$SLURM_ARRAY_TASK_ID"
    python -u -m gradelab.compare "$config" measure "player=$SLURM_ARRAY_TASK_ID"
done
date
