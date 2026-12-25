#!/bin/bash
# Repeat Previous Hard with the settings of Lu et al. (arXiv:2303.03982), 8 seeds.
# Submit from the repository root, once per memory type:
#   sbatch s5_notes/hpc/repeat_previous.sbatch s5
#   sbatch s5_notes/hpc/repeat_previous.sbatch gru
# Anything after the memory type overrides the config, e.g. TOTAL_TIMESTEPS=655360.
#SBATCH --job-name=s5-repeat-previous
#SBATCH --account=dai-labor
#SBATCH --partition=gpu_short
#SBATCH --gres=gpu:tesla:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=23:00:00
#SBATCH --output=slurm-%j.out
set -euo pipefail

RNN_TYPE=${1:?give s5 or gru}
shift
PYTHON=${PYTHON:-$HOME/venvs/jaxmarl/bin/python}
OUT=results/repeat_previous_hard/${RNN_TYPE}_${SLURM_JOB_ID:-local}
mkdir -p "$OUT"
git rev-parse HEAD > "$OUT/commit.txt"

# Train on the GPU. "cpu" must be listed too: the logging callback runs there.
export JAX_PLATFORMS=${JAX_PLATFORMS:-cuda,cpu}
# Every update is also logged to disk, so a job that is cut off still leaves curves.
export WANDB_DIR=$OUT
"$PYTHON" -c "import jax; print(jax.__version__, jax.devices())"
# With "cuda,cpu" JAX quietly uses the CPU if it sees no GPU, so stop here instead.
if [[ $JAX_PLATFORMS == cuda* ]]; then
    "$PYTHON" -c "import jax; assert jax.default_backend() == 'gpu', 'no GPU found'"
fi

time "$PYTHON" baselines/IPPO/ippo_rnn.py \
    --config-name=ippo_rnn_repeat_previous \
    RNN_TYPE="$RNN_TYPE" NUM_SEEDS=8 TEST_DURING_TRAINING=False \
    WANDB_MODE=offline +WANDB_LOG_ALL_SEEDS=True PROJECT=s5 \
    SAVE_PATH="$OUT" hydra.run.dir="$OUT/hydra" "$@"

"$PYTHON" s5_notes/hpc/summary.py "$OUT"
