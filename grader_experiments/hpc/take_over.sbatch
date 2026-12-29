#!/bin/bash
# Continue a running length job on a faster GPU, one job per player:
#   sbatch -p PARTITION --gres=gpu:TYPE:1 --time=... hpc/take_over.sbatch 14 OLD_JOB
# The old job keeps working until this one has a GPU. Then its task for the same player
# is cancelled, and this job goes on from the last save. Two jobs must never write the
# same files, so if the old task doesn't end, this one stops and changes nothing.
#SBATCH --job-name=take-over
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --array=0-4
#SBATCH --output=hpc/log_%x_%A_%a.txt
set -euo pipefail
points="${1:?6 or 14}"
old="${2:?number of the old job}_$SLURM_ARRAY_TASK_ID"

is_there() {  # fails the whole job if the queue can't be read
    local queue
    queue=$(squeue -h -r --me -o %i) || { echo "STOPPED: can't read the queue"; exit 1; }
    grep -qx "$old" <<<"$queue"
}
if is_there; then
    echo "Taking over from $old"
    scancel "$old"
    for _ in $(seq 60); do
        is_there || break
        sleep "${WAIT:-10}"
    done
    if is_there; then echo "STOPPED: $old is still there"; exit 1; fi
fi
exec bash hpc/length.sbatch "$points"
