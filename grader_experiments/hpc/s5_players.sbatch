#!/bin/bash
# Players with memory and graders on their games, one job per player: trains the player,
# erases its memory, saves positions with true values, trains the graders.
# Choose the GPU when submitting, from grader_experiments:
#   sbatch -p PARTITION --gres=gpu:TYPE:1 hpc/s5_players.sbatch configs/hanabi_s5_players.yaml
# Submit it again to continue after a stop: finished parts are kept, and the player is
# saved every 50 updates. When all jobs are done: hpc/graders_report.sbatch, same config.
#SBATCH --job-name=s5-players
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=08:00:00
#SBATCH --array=0-4
#SBATCH --output=hpc/log_%x_%A_%a.txt
set -euo pipefail
config="${1:?name a config, such as configs/hanabi_s5_players.yaml}"
player="player=$SLURM_ARRAY_TASK_ID"
source "../../${VENV:-venv-catan}/bin/activate"
export PYTHONPATH="$(cd .. && pwd)"  # the code next to this script, not another clone
nvidia-smi
git rev-parse HEAD
python -c "import jax; d = jax.devices(); print(d); assert d[0].platform == '${PLATFORM:-gpu}'"
for stage in player positions graders; do
    date "+%F %T $stage"
    python -u -m gradelab.run "$config" "$stage" "$player"
    if [ "$stage" = player ]; then
        date "+%F %T erase memory"
        python -u -m gradelab.erase_memory "$config" test "$player"
    fi
done
date "+%F %T done"
