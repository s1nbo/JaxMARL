#!/bin/bash
# Follows the changed moves of the players trained with the block and with the drift limit,
# one job per player. No training, under 1 GB of GPU memory, so a weak GPU is enough.
# From grader_experiments: bash hpc/submit_block_moves.sh. By hand:
#   sbatch -p PARTITION --gres=gpu:TYPE:1 --time=... hpc/block_moves.sbatch
#   sbatch -p PARTITION --gres=gpu:TYPE:1 --time=01:00:00 --array=0 \
#       --dependency=afterok:JOB hpc/block_moves.sbatch report
# Submit it again to continue after a stop: every finished batch is saved.
#SBATCH --job-name=blockmoves
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=08:00:00
#SBATCH --array=0-4
#SBATCH --output=hpc/log_%x_%A_%a.txt
set -euo pipefail
source "../../${VENV:-venv-catan}/bin/activate"
export PYTHONPATH="$(cd .. && pwd)"  # the code next to this script, not another clone
unset JAX_PLATFORMS  # sbatch passes on the caller's setting, and "cpu" hides the GPU
nvidia-smi
git rev-parse HEAD
python -c "import jax; d = jax.devices(); print(d); assert d[0].platform == '${PLATFORM:-gpu}'"
if [ "${1:-measure}" = report ]; then
  out=runs/block_moves_reports
  rm -rf $out && mkdir -p $out
  git rev-parse HEAD > $out/commit.txt
  for c in block drift; do
    python -m gradelab.run_move_effects configs/move_effects_catan_$c.yaml report > $out/$c.txt
    cp runs/move_effects_catan_$c/report.json $out/$c.json
  done
  python -m gradelab.block_moves --block $out/block.json --drift $out/drift.json > $out/rules.txt
  touch $out/finished
  exit
fi
for c in block drift; do
  python -u -m gradelab.run_move_effects configs/move_effects_catan_$c.yaml \
    measure "player=$SLURM_ARRAY_TASK_ID"
done
