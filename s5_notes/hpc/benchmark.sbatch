#!/bin/bash
# One part of the 20-seed results for the pull request: 10 seeds of one setting.
# Submit from the repository root, with SEED 0 and SEED 1 for 20 seeds in total:
#   sbatch s5_notes/hpc/benchmark.sbatch ippo|mappo TASK s5|gru SEED [overrides]
# TASK is repeat_previous, predator_prey_grid or traffic_junction_grid.
# Anything after SEED overrides the config, e.g. TOTAL_TIMESTEPS=655360 for a trial.
#SBATCH --job-name=s5-benchmark
#SBATCH --account=dai-labor
#SBATCH --partition=gpu_short
#SBATCH --gres=gpu:tesla:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=23:00:00
#SBATCH --output=slurm-%j.out
set -euo pipefail

ALG=${1:?give ippo or mappo}
TASK=${2:?give the task}
RNN_TYPE=${3:?give s5 or gru}
SEED=${4:?give the seed}
shift 4
case $ALG in
    ippo) SCRIPT=baselines/IPPO/ippo_rnn.py CONFIG=ippo_rnn_$TASK ;;
    mappo) SCRIPT=baselines/MAPPO/mappo_rnn.py CONFIG=mappo_homogenous_rnn_$TASK ;;
    *) echo "unknown algorithm $ALG"; exit 1 ;;
esac
PYTHON=${PYTHON:-$HOME/venvs/jaxmarl/bin/python}
JOB=${SLURM_JOB_ID:-local}
# Runs with overrides are kept apart, so that a trial never ends up in the results.
KIND=full
[[ $# -gt 0 ]] && KIND=trial
OUT=results/benchmark/$KIND/${ALG}_$TASK/$RNN_TYPE/seed${SEED}_$JOB
mkdir -p "$OUT"
git rev-parse HEAD > "$OUT/commit.txt"
echo "$ALG $TASK $RNN_TYPE seed $SEED overrides: $*"

# "cpu" must be listed too: the logging callback runs there.
export JAX_PLATFORMS=${JAX_PLATFORMS:-cuda,cpu}
# MAPPO with S5 on Repeat Previous needs about 11 GB, close to the default limit of 75%.
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.9
export WANDB_DIR=$OUT
"$PYTHON" -c "import jax; print(jax.__version__, jax.devices())"
# With "cuda,cpu" JAX quietly uses the CPU if it sees no GPU, so stop here instead.
if [[ $JAX_PLATFORMS == cuda* ]]; then
    "$PYTHON" -c "import jax; assert jax.default_backend() == 'gpu', 'no GPU found'"
fi

time "$PYTHON" "$SCRIPT" --config-name="$CONFIG" \
    RNN_TYPE="$RNN_TYPE" SEED="$SEED" NUM_SEEDS=10 TEST_DURING_TRAINING=False \
    WANDB_MODE=offline +WANDB_LOG_ALL_SEEDS=True PROJECT=s5 \
    SAVE_PATH="$OUT" hydra.run.dir="$OUT/hydra" "$@"

"$PYTHON" s5_notes/hpc/summary.py "$OUT"
