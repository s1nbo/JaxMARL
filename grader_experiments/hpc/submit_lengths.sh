#!/bin/bash
# On the login node: bash hpc/submit_lengths.sh
# Submits training against the S5 graders and the games to 6 and 14 points. Expects the
# clone jaxmarl_s5 with the players and graders next to this one. Safe to run twice.
cd "$(dirname "$0")/.." || exit 1
source_runs="$(cd ../.. && pwd)/jaxmarl_s5/grader_experiments/runs"
stop() { echo "STOPPED: $1. Nothing was submitted."; exit 1; }
mkdir -p runs
for r in catan_players catan_s5; do
    [ -e runs/$r ] || ln -s "$source_runs/$r" runs/$r
done
for p in 0 1 2 3 4; do
    for f in runs/catan_players/$p/{checkpoint.msgpack,config.json} \
        runs/catan_s5/player_$p/graders_{0,1,2}.pkl; do
        [ -s $f ] || stop "missing $f"
    done
done
git rev-parse HEAD

# send NAME HOURS SCRIPT ARGUMENT [TYPES]: HOURS is a guess for one player on an A100. Takes the
# GPU type on which the job should end first, by the cluster's own estimate of the
# start. A V100S counts as half and a P100 (tesla) as a quarter as fast as an A100.
# The long runs name their TYPES, to keep the A100 free for runs that decide more.
send() {
    local name=$1 hours=$2 script=$3 argument=$4 types=${5:-a100 v100s tesla} mark=runs/job_$1.txt
    local partition type slower gpu start end best="" first=0 job
    [ ! -f $mark ] || { echo "$name was already submitted as job $(cat $mark)"; return; }
    [ -z "$(squeue -h --me -n $name </dev/null)" ] || { echo "$name is already in the queue"; return; }
    while read -r partition type slower; do
        [[ " $types " == *" $type "* ]] || continue
        gpu="-p $partition --gres=gpu:$type:1 --time=$((hours * slower * 2)):00:00"
        start=$(sbatch --test-only $gpu --job-name=$name $script $argument 2>&1 </dev/null |
            grep -o 'start at [^ ]*' | tail -n 1 | cut -d' ' -f3)
        [ -n "$start" ] || { echo "$name on $type: no estimate"; continue; }
        end=$(($(date -d "$start" +%s) + hours * slower * 3600))
        echo "$name on $type: start $start, end about $(date -d @$end '+%d %b %H:%M')"
        if [ -z "$best" ] || [ $end -lt $first ]; then first=$end best=$gpu; fi
    done <<<"gpu_short,gpu a100 1
scioi_gpu v100s 2
gpu tesla 4"
    [ -n "$best" ] || { echo "FAILED: $name was not submitted, no GPU type accepted it"; return; }
    job=$(sbatch --parsable $best --job-name=$name $script $argument </dev/null) ||
        { echo "FAILED: $name was not submitted"; return; }
    echo $job >$mark
    echo "OK: $name is job $job ($best)"
}
send s5-reward 2 hpc/exploit.sbatch configs/exploit_catan_s5.yaml
send points6 3 hpc/length.sbatch 6 "v100s tesla"
send points14 6 hpc/length.sbatch 14 "v100s tesla"
squeue --me
