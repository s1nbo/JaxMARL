#!/bin/bash
# Three small runs in one job per player:
#   1. trains Hanabi players on the simple graders with two more seeds,
#   2. follows their changed moves,
#   3. judges the Hanabi and Catan graders on single moves that nobody was trained on.
# Choose the GPU when submitting, from grader_experiments:
#   sbatch -p PARTITION --gres=gpu:TYPE:1 hpc/move_checks.sbatch
# Submit it again to continue after a stop: finished parts are saved. When all five are
# done, one more job makes the reports, and those of the earlier move effects again with
# finer steps of the probability:
#   sbatch -p PARTITION --gres=gpu:TYPE:1 --array=0 --dependency=afterok:JOB \
#       hpc/move_checks.sbatch report
#SBATCH --job-name=checks
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=05:00:00
#SBATCH --array=0-4
#SBATCH --output=hpc/log_%x_%A_%a.txt
set -euo pipefail
source "../../${VENV:-venv-catan}/bin/activate"
export PYTHONPATH="$(cd .. && pwd)"  # the code next to this script, not another clone
nvidia-smi
git rev-parse HEAD
python -c "import jax; d = jax.devices(); print(d); assert d[0].platform == '${PLATFORM:-gpu}'"
if [ "${1:-measure}" = report ]; then
  out=runs/move_checks_reports
  rm -rf $out && mkdir -p $out
  git rev-parse HEAD > $out/commit.txt
  report() { python -m "gradelab.$1" "configs/$2.yaml" report > "$out/$2.txt"; cp "runs/$2/report.json" "$out/$2.json"; }
  report run_exploit exploit_hanabi_simple_repeat
  for c in catan catan_repeat hanabi hanabi_repeat; do report run_move_effects move_effects_$c; done
  python -m gradelab.move_rules runs/move_effects_hanabi_repeat/report.json \
    --seen runs/move_effects_hanabi/report.json > $out/rules_hanabi_repeat.txt
  for c in hanabi catan; do report run_move_checks move_checks_$c; done
  touch $out/finished
  exit
fi
me="player=$SLURM_ARRAY_TASK_ID"
python -u -m gradelab.run_exploit configs/exploit_hanabi_simple_repeat.yaml train "$me"
python -u -m gradelab.run_move_effects configs/move_effects_hanabi_repeat.yaml measure "$me"
python -u -m gradelab.run_move_checks configs/move_checks_hanabi.yaml measure "$me"
python -u -m gradelab.run_move_checks configs/move_checks_catan.yaml measure "$me"
