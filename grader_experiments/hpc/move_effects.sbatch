#!/bin/bash
# Follows the changed moves of trained players, one job per player. No training.
# Choose the GPU when submitting, from grader_experiments:
#   sbatch -p PARTITION --gres=gpu:TYPE:1 hpc/move_effects.sbatch configs/move_effects_catan.yaml
# Submit it again to continue after a stop: every finished batch is saved.
# The job that finishes last makes the report.
#SBATCH --job-name=moves
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --array=0-4
#SBATCH --output=hpc/log_%x_%A_%a.txt
set -euo pipefail
config="${1:?name a config, such as configs/move_effects_catan.yaml}"
source "../../${VENV:-venv-catan}/bin/activate"
export PYTHONPATH="$(cd .. && pwd)"  # the code next to this script, not another clone
nvidia-smi
git rev-parse HEAD
python -c "import jax; d = jax.devices(); print(d); assert d[0].platform == '${PLATFORM:-gpu}'"
python -u -m gradelab.run_move_effects "$config" measure "player=$SLURM_ARRAY_TASK_ID"
folder="$(python -c "import sys, yaml; print(yaml.safe_load(open(sys.argv[1]))['out'])" "$config")"
name="$(basename "$config" .yaml)"
if bash hpc/last_one.sh "$folder" "$name"; then
    git rev-parse HEAD > "$folder/commit.txt"
    python -u -m gradelab.run_move_effects "$config" report
    python -u -m gradelab.move_rules "$folder/report.json" | tee "$folder/rules.txt"
    touch "$folder/finished_$name/reports_made"
fi
