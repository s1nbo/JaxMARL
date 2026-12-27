#!/bin/bash
# From grader_experiments, naming a free GPU:
#   sbatch -p PARTITION --gres=gpu:TYPE:1 hpc/lr_check.sbatch configs/hanabi_lr.yaml configs/catan_lr.yaml
# One job per player. Submit it again to continue: finished graders are kept.
#SBATCH --job-name=lr-check
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --array=0-4
#SBATCH --output=hpc/log_%x_%A_%a.txt
set -euo pipefail
: "${1:?name a config, such as configs/catan_lr.yaml}"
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
    python -u -m gradelab.lr_check "$config" train "player=$SLURM_ARRAY_TASK_ID"
done
