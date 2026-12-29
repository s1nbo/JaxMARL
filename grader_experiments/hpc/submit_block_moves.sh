#!/bin/bash
# On the login node: bash hpc/submit_block_moves.sh
# Submits the move count of the players trained with the block and with the drift limit,
# and its report. No training. Expects the clones jaxmarl_s5 (players, graders) and
# jaxmarl_block (trained players) next to this one. Safe to run twice.
cd "$(dirname "$0")/.." || exit 1
clones="$(cd ../.. && pwd)"
mark=runs/block_moves_job.txt
stop() { echo "STOPPED: $1. Nothing was submitted."; exit 1; }
[ ! -f $mark ] || { echo "ALREADY SUBMITTED as job $(paste -sd, $mark)"; squeue --me; exit 0; }
[ -z "$(squeue -h --me -n blockmoves </dev/null)" ] || stop "blockmoves is already in the queue"
mkdir -p runs
for r in s5/catan_players s5/catan_s5 block/exploit_catan_block block/exploit_catan_drift; do
    [ -e runs/${r#*/} ] || ln -s "$clones/jaxmarl_${r%%/*}/grader_experiments/runs/${r#*/}" runs/${r#*/}
done
for p in 0 1 2 3 4; do
    files="runs/catan_players/$p/checkpoint.msgpack runs/catan_players/$p/config.json"
    for g in 0 1 2; do
        files="$files runs/catan_s5/player_$p/graders_$g.pkl"
        for arm in block drift; do
            files="$files runs/exploit_catan_$arm/player_$p/graders_$g/seed_0/position.pkl"
        done
    done
    for f in $files; do [ -s $f ] || stop "missing $f"; done
done
git rev-parse HEAD

# Takes the GPU type on which the job should end first, by the cluster's own estimate of
# the start. Hours are for one player: 6 runs of 34 minutes on a V100S (measured with the
# move checks), 2.5 times that on a P100 (a guess). The A100 stays free for training.
best="" first=0
while read -r partition type hours limit; do
    gpu="-p $partition --gres=gpu:$type:1"
    start=$(sbatch --test-only $gpu --time=$limit:00:00 hpc/block_moves.sbatch 2>&1 </dev/null |
        grep -o 'start at [^ ]*' | tail -n 1 | cut -d' ' -f3)
    [ -n "$start" ] || { echo "$type: no estimate"; continue; }
    end=$(($(date -d "$start" +%s) + hours * 3600))
    echo "$type: start $start, end about $(date -d @$end '+%d %b %H:%M')"
    if [ -z "$best" ] || [ $end -lt $first ]; then first=$end best=$gpu time=$limit; fi
done <<<"scioi_gpu v100s 4 8
gpu tesla 9 20"
[ -n "$best" ] || stop "no GPU type accepted the job"
job=$(sbatch --parsable $best --time=$time:00:00 hpc/block_moves.sbatch </dev/null) ||
    stop "sbatch refused the job"
echo $job >$mark
report=$(sbatch --parsable $best --time=01:00:00 --array=0 --dependency=afterok:$job \
    hpc/block_moves.sbatch report </dev/null) && echo $report >>$mark ||
    echo "NOTE: the report job was refused, the measuring runs all the same"
echo "OK: blockmoves is job $job, its report ${report:-missing} ($best)"
squeue --me
