#!/bin/bash
# On the login node: bash hpc/submit_shared_moves.sh
# Submits hpc/shared_moves.sbatch. Expects the clones jaxmarl_moves (original players,
# trained players) and jaxmarl_s5 (graders) next to this one. Safe to run twice: while the
# job runs it only shows the queue, after a stop it continues the unfinished players.
cd "$(dirname "$0")/.." || exit 1
clones="$(cd ../.. && pwd)"
mark=runs/shared_moves_job.txt
stop() { echo "STOPPED: $1. Nothing was submitted."; exit 1; }
if [ -n "$(squeue -h --me -n sharedmoves </dev/null)" ]; then
    echo "ALREADY SUBMITTED as job $(paste -sd, $mark)"; squeue --me; exit 0
fi
mkdir -p runs
for r in moves/catan_players moves/move_effects_catan moves/move_effects_catan_repeat s5/catan_s5; do
    [ -e runs/${r#*/} ] || ln -s "$clones/jaxmarl_${r%%/*}/grader_experiments/runs/${r#*/}" runs/${r#*/}
done
open=""
for p in 0 1 2 3 4; do
    [ -s runs/shared_moves_catan/player_$p.json ] || open="$open,$p"
    for f in runs/catan_players/$p/{checkpoint.msgpack,config.json} \
        runs/catan_s5/player_$p/graders_{0,1,2}.pkl \
        runs/move_effects_catan/player_$p/graders_0/seed_0/position_actor.pkl \
        runs/move_effects_catan_repeat/player_$p/graders_{1,2}/seed_0/position_actor.pkl; do
        [ -s $f ] || stop "missing $f"
    done
done
[ -n "$open" ] || { echo "OK: all five players are done, nothing to submit"; exit 0; }
git rev-parse HEAD

# Takes the GPU type on which the job should end first, by the cluster's own estimate of
# the start. Hours are for one player: 3 runs of 34 minutes on a V100S, of 95 minutes on a
# P100 (jobs 2259618 and 2261839). The A100 stays free for training.
best="" first=0
while read -r partition type hours limit; do
    gpu="-p $partition --gres=gpu:$type:1"
    start=$(sbatch --test-only $gpu --time=$limit:00:00 hpc/shared_moves.sbatch 2>&1 </dev/null |
        grep -o 'start at [^ ]*' | tail -n 1 | cut -d' ' -f3)
    [ -n "$start" ] || { echo "$type: no estimate"; continue; }
    end=$(($(date -d "$start" +%s) + hours * 3600))
    echo "$type: start $start, end about $(date -d @$end '+%d %b %H:%M')"
    if [ -z "$best" ] || [ $end -lt $first ]; then first=$end best=$gpu time=$limit; fi
done <<<"scioi_gpu v100s 2 5
gpu tesla 5 10"
[ -n "$best" ] || stop "no GPU type accepted the job"
job=$(sbatch --parsable $best --time=$time:00:00 --array=${open#,} hpc/shared_moves.sbatch </dev/null) ||
    stop "sbatch refused the job"
echo $job >>$mark
echo "OK: sharedmoves is job $job, players ${open#,} ($best)"
squeue --me
