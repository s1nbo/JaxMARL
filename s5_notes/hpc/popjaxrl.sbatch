#!/bin/bash
# Repeat Previous Hard with the paper authors' own S5 code and settings, 8 seeds.
# Needs their repository next to this one, at the commit below:
#   git clone https://github.com/luchris429/popjaxrl.git ~/popjaxrl
# Submit from the root of this repository. A number of updates makes it a trial:
#   sbatch s5_notes/hpc/popjaxrl.sbatch 10
#   sbatch s5_notes/hpc/popjaxrl.sbatch
#SBATCH --job-name=popjaxrl
#SBATCH --account=dai-labor
#SBATCH --partition=gpu_short
#SBATCH --gres=gpu:tesla:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=23:00:00
#SBATCH --output=slurm-%j.out
set -euo pipefail

UPDATES=${1:-}
PYTHON=${PYTHON:-$HOME/venvs/jaxmarl/bin/python}
POPJAXRL=${POPJAXRL:-$HOME/popjaxrl}
COMMIT=12e5d42
OUT=results/popjaxrl_repeat_previous_hard/s5_${SLURM_JOB_ID:-local}
mkdir -p "$OUT"

if [[ $(git -C "$POPJAXRL" rev-parse HEAD) != $COMMIT* ]]; then
    echo "$POPJAXRL is not at commit $COMMIT"
    exit 1
fi
{ git -C "$POPJAXRL" rev-parse HEAD; git rev-parse HEAD; } > "$OUT/commit.txt"

# "cpu" must be listed too: their code prints each update through a callback there.
export JAX_PLATFORMS=${JAX_PLATFORMS:-cuda,cpu}
"$PYTHON" -c "import jax; print(jax.__version__, jax.devices())"
# With "cuda,cpu" JAX quietly uses the CPU if it sees no GPU, so stop here instead.
if [[ $JAX_PLATFORMS == cuda* ]]; then
    "$PYTHON" -c "import jax; assert jax.default_backend() == 'gpu', 'no GPU found'"
fi

# shellcheck disable=SC2086
time "$PYTHON" -u s5_notes/hpc/run_popjaxrl.py "$POPJAXRL" "$OUT" $UPDATES
"$PYTHON" s5_notes/hpc/summary.py "$OUT"
