#!/bin/bash
# On the login node: bash hpc/submit_take_over.sh
# The jobs points6 and points14 are slow on a P100, and points14 can't finish within its
# limit. Puts an A100 job behind each, see hpc/take_over.sbatch. Safe to run twice.
cd "$(dirname "$0")/.." || exit 1
send() { # POINTS LIMIT
    local name=points$1-a100 old job mark=runs/job_points$1-a100.txt
    [ ! -f $mark ] || { echo "$name was already submitted as job $(cat $mark)"; return; }
    [ -z "$(squeue -h --me -n $name </dev/null)" ] || { echo "$name is already in the queue"; return; }
    old=$(cat runs/job_points$1.txt) || { echo "FAILED: the old job of $name is not known"; return; }
    job=$(sbatch --parsable -p gpu_short,gpu --gres=gpu:a100:1 --time=$2 --job-name=$name \
        hpc/take_over.sbatch $1 $old </dev/null) || { echo "FAILED: $name was not submitted"; return; }
    echo $job >$mark
    echo "OK: $name is job $job, it takes over from $old"
}
send 14 08:00:00
send 6 04:00:00
