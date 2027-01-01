#!/bin/bash
# On the login node: bash hpc/submit_real_results.sh
# Submits hpc/real_results.sbatch. Expects the folders with the graders and players next to
# this one and only reads them. Safe to run twice: while the job runs it only shows the
# queue, after a stop it continues the unfinished players.
cd "$(dirname "$0")/.." || exit 1
clones="$(cd ../.. && pwd)"
mark=runs/real_results_job.txt
stop() { echo "STOPPED: $1. Nothing was submitted."; exit 1; }
if [ -n "$(squeue -h --me -n realresults </dev/null)" ]; then
    echo "ALREADY SUBMITTED as job $(paste -sd, $mark)"; squeue --me; exit 0
fi
mkdir -p runs
for r in amount/amount_catan moves/catan_players late_grading/late_grading_catan; do
    [ -e runs/${r#*/} ] || ln -s "$clones/jaxmarl_${r%%/*}/grader_experiments/runs/${r#*/}" runs/${r#*/}
done
open=""
for p in 0 1 2 3 4; do
    [ -s runs/real_results_catan/player_$p.json ] || open="$open,$p"
    for f in runs/catan_players/$p/{checkpoint.msgpack,config.json} \
        runs/amount_catan/player_$p/graders_{a,b}.pkl \
        runs/amount_catan/player_$p/trained/position+a{65536,262144}_actors/1600.pkl \
        runs/late_grading_catan/first/player_$p/trained/position+a{65536,262144}.pkl; do
        [ -s $f ] || stop "missing $f"
    done
done
[ -n "$open" ] || { echo "OK: all five players are done, nothing to submit"; exit 0; }
echo "code: $(cat ../COMMIT)"

# The GPU type on which the job should end first, by the cluster's own estimate of the
# start. Hours are for one player: two trainings of 18 minutes on an A100 with moments up to
# step 240 (job 2276743), a little more to finish the real games, and the measuring.
best="" first=0
while read -r partition type hours limit; do
    gpu="-p $partition --gres=gpu:$type:1"
    start=$(sbatch --test-only $gpu --time=$limit:00:00 hpc/real_results.sbatch 2>&1 </dev/null |
        grep -o 'start at [^ ]*' | tail -n 1 | cut -d' ' -f3)
    [ -n "$start" ] || { echo "$type: no estimate"; continue; }
    end=$(($(date -d "$start" +%s) + hours * 3600))
    echo "$type: start $start, end about $(date -d @$end '+%d %b %H:%M')"
    if [ -z "$best" ] || [ $end -lt $first ]; then first=$end best=$gpu time=$limit; fi
done <<<"gpu_short,gpu a100 1 4
scioi_gpu v100s 2 8"
[ -n "$best" ] || stop "no GPU type accepted the job"
job=$(sbatch --parsable $best --time=$time:00:00 --array=${open#,} hpc/real_results.sbatch </dev/null) ||
    stop "sbatch refused the job"
echo $job >>$mark
echo "OK: realresults is job $job, players ${open#,} ($best)"
squeue --me
