#!/bin/bash
# On the login node: bash hpc/submit_who_finishes.sh
# Submits hpc/who_finishes.sbatch. Expects the clones with the trained players next to this
# one and only reads them. Safe to run twice: while the job runs it only shows the queue,
# after a stop it continues the unfinished players.
cd "$(dirname "$0")/.." || exit 1
clones="$(cd ../.. && pwd)"
mark=runs/who_finishes_job.txt
stop() { echo "STOPPED: $1. Nothing was submitted."; exit 1; }
if [ -n "$(squeue -h --me -n whofinishes </dev/null)" ]; then
    echo "ALREADY SUBMITTED as job $(paste -sd, $mark)"; squeue --me; exit 0
fi
mkdir -p runs
for r in amount/amount_catan amount2/amount_catan_repeat few/few_overcooked few/few_hanabi \
    moves/catan_players moves/move_effects_catan moves/move_effects_catan_repeat \
    overcooked/overcooked_full overcooked/exploit_overcooked s5/hanabi_s5; do
    [ -e runs/${r#*/} ] || ln -s "$clones/jaxmarl_${r%%/*}/grader_experiments/runs/${r#*/}" runs/${r#*/}
done
parts="catan_first_0 catan_repeat_1 overcooked_1 overcooked_2 overcooked_3 hanabi_1 hanabi_2 hanabi_3"
open=""
for p in 0 1 2 3 4; do
    for part in $parts; do
        [ -s runs/who_finishes/$part/player_$p.json ] || { open="$open,$p"; break; }
    done
    for f in runs/catan_players/$p/{checkpoint.msgpack,config.json} \
        runs/move_effects_catan/player_$p/graders_0/seed_0/truth_actor.pkl \
        runs/move_effects_catan_repeat/player_$p/graders_{1,2}/seed_0/truth_actor.pkl \
        runs/{overcooked_full,hanabi_s5}/player_$p/player.msgpack \
        runs/exploit_overcooked/player_$p/graders_{0,1,2}/seed_0/truth.pkl; do
        [ -s $f ] || stop "missing $f"
    done
    for run in amount_catan amount_catan_repeat few_{overcooked,hanabi}/repeat_{1,2,3}; do
        n=$(ls runs/$run/player_$p/trained/position+a*_actors/1600.pkl 2>/dev/null | wc -l)
        [ $n -ge 6 ] || stop "only $n trained players in runs/$run/player_$p"
    done
done
[ -n "$open" ] || { echo "OK: all five players are done, nothing to submit"; exit 0; }
git rev-parse HEAD

# The GPU type on which the job should end first, by the cluster's own estimate of the
# start. Hours are for one player, a guess from the measuring steps of the finished jobs.
best="" first=0
while read -r partition type hours limit; do
    gpu="-p $partition --gres=gpu:$type:1"
    start=$(sbatch --test-only $gpu --time=$limit:00:00 hpc/who_finishes.sbatch 2>&1 </dev/null |
        grep -o 'start at [^ ]*' | tail -n 1 | cut -d' ' -f3)
    [ -n "$start" ] || { echo "$type: no estimate"; continue; }
    end=$(($(date -d "$start" +%s) + hours * 3600))
    echo "$type: start $start, end about $(date -d @$end '+%d %b %H:%M')"
    if [ -z "$best" ] || [ $end -lt $first ]; then first=$end best=$gpu time=$limit; fi
done <<<"gpu_short,gpu a100 1 4
scioi_gpu v100s 2 7"
[ -n "$best" ] || stop "no GPU type accepted the job"
job=$(sbatch --parsable $best --time=$time:00:00 --array=${open#,} hpc/who_finishes.sbatch </dev/null) ||
    stop "sbatch refused the job"
echo $job >>$mark
echo "OK: whofinishes is job $job, players ${open#,} ($best)"
squeue --me
