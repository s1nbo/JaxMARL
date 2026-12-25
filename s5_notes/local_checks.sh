#!/bin/bash
# Small S5 and GRU runs that fit on a laptop CPU. Both get identical settings.
# Usage: PYTHON=.venv/bin/python s5_notes/local_checks.sh TASK s5|gru
# These are sanity checks, not reproductions of the paper: networks, batch sizes and
# training lengths are far below Lu et al., Table 3.
set -euo pipefail
TASK=$1 RNN_TYPE=$2
export PYTHONPATH=$PWD JAX_PLATFORMS=cpu
OUT=results/local_checks/$TASK/$RNN_TYPE
mkdir -p "$OUT"
git rev-parse HEAD > "$OUT/commit.txt"

COMMON="RNN_TYPE=$RNN_TYPE NUM_SEEDS=3 TEST_DURING_TRAINING=False WANDB_MODE=disabled
    HIDDEN_SIZE=64 S5_SSM_SIZE=64 S5_N_LAYERS=2 SAVE_PATH=$OUT hydra.run.dir=$OUT/hydra"
POPGYM="ENCODER_SIZES=[64,64] HEAD_SIZES=[64] NUM_ENVS=32 NUM_MINIBATCHES=4 NUM_STEPS=512
    UPDATE_EPOCHS=8 LR=5e-4 TOTAL_TIMESTEPS=1e6"
CARTPOLE="--config-name=ippo_rnn_stateless_cartpole $POPGYM"
REPEAT="--config-name=ippo_rnn_repeat_previous $POPGYM"
GRID="--config-name=ippo_rnn_predator_prey_grid NUM_ENVS=32 TOTAL_TIMESTEPS=1e6"
IPPO=baselines/IPPO/ippo_rnn.py
MAPPO=baselines/MAPPO/mappo_rnn.py

case $TASK in
    cartpole_hard) ARGS="$IPPO $CARTPOLE" ;;
    noisy_cartpole_hard)
        ARGS="$IPPO $CARTPOLE ENV_KWARGS.max_steps=200 ENV_KWARGS.noise_sigma=0.3" ;;
    repeat_easy) ARGS="$IPPO $REPEAT ENV_KWARGS.num_decks=1 ENV_KWARGS.k=4" ;;
    repeat_medium) ARGS="$IPPO $REPEAT ENV_KWARGS.num_decks=2 ENV_KWARGS.k=32" ;;
    predator_prey_ippo) ARGS="$IPPO $GRID" ;;
    predator_prey_mappo)
        ARGS="$MAPPO --config-name=mappo_homogenous_rnn_predator_prey_grid
            NUM_ENVS=32 TOTAL_TIMESTEPS=1e6" ;;
    *) echo "unknown task $TASK"; exit 1 ;;
esac
# shellcheck disable=SC2086
time ${PYTHON:-python} $ARGS $COMMON
"${PYTHON:-python}" s5_notes/hpc/summary.py "$OUT"
