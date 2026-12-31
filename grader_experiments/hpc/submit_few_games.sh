#!/bin/bash
# On the login node: bash hpc/submit_few_games.sh
# Submits hpc/few_games.sbatch for Overcooked and Hanabi. Expects the clones
# jaxmarl_overcooked and jaxmarl_s5 (players, positions, control) next to this one. Safe to
# run twice: a game whose job waits or runs is left alone, a stopped one is continued.
cd "$(dirname "$0")/.." || exit 1
clones="$(cd ../.. && pwd)"
stop() { echo "STOPPED: $1. Nothing more was submitted."; exit 1; }
mkdir -p runs
for r in overcooked/overcooked_full overcooked/exploit_overcooked s5/hanabi_s5; do
    [ -e runs/${r#*/} ] || ln -s "$clones/jaxmarl_${r%%/*}/grader_experiments/runs/${r#*/}" runs/${r#*/}
done
for p in 0 1 2 3 4; do
    for f in runs/{overcooked_full,hanabi_s5}/player_$p/{player.msgpack,positions.pkl} \
        runs/exploit_overcooked/player_$p/graders_{0,1,2}/seed_0/truth.pkl; do
        [ -s $f ] || stop "missing $f"
    done
done
git rev-parse HEAD

# The GPU type on which the job should end first, by the cluster's own estimate of the
# start. Hours are for one player: 55 minutes per repeat of Overcooked on an A100 (job
# 2266712), the rest is a guess.
pick() {  # hours on an A100, hours on a V100S
    best="" first=0
    while read -r partition type hours limit; do
        gpu="-p $partition --gres=gpu:$type:1"
        start=$(sbatch --test-only $gpu --time=$limit:00:00 hpc/few_games.sbatch x 2>&1 </dev/null |
            grep -o 'start at [^ ]*' | tail -n 1 | cut -d' ' -f3)
        [ -n "$start" ] || { echo "  $type: no estimate"; continue; }
        end=$(($(date -d "$start" +%s) + hours * 3600))
        echo "  $type: start $start, end about $(date -d @$end '+%d %b %H:%M')"
        if [ -z "$best" ] || [ $end -lt $first ]; then first=$end best=$gpu time=$limit; fi
    done <<<"gpu_short,gpu a100 $1 8
scioi_gpu v100s $2 14"
    [ -n "$best" ] || stop "no GPU type accepted the job"
}
for game in overcooked hanabi; do
    mark=runs/few_${game}_job.txt
    if [ -n "$(squeue -h --me -n few-$game </dev/null)" ]; then
        echo "ALREADY SUBMITTED: few-$game is job $(paste -sd, $mark)"; continue
    fi
    open=""
    for p in 0 1 2 3 4; do
        for r in 1 2 3; do
            [ -s runs/few_$game/repeat_$r/player_$p/measured.pkl ] || { open="$open,$p"; break; }
        done
    done
    [ -n "$open" ] || { echo "OK: few-$game is done, nothing to submit"; continue; }
    echo "few-$game:"
    if [ $game = overcooked ]; then pick 3 5; else pick 2 4; fi
    job=$(sbatch --parsable $best --time=$time:00:00 --array=${open#,} --job-name=few-$game \
        hpc/few_games.sbatch configs/few_$game.yaml </dev/null) || stop "sbatch refused few-$game"
    echo $job >>$mark
    echo "OK: few-$game is job $job, players ${open#,} ($best)"
done
squeue --me
