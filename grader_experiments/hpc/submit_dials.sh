#!/bin/bash
# On the login node: bash hpc/submit_dials.sh
# The same command for both steps of configs/dials_catan.yaml, safe to run at any time:
#   1st time:  submits all of double_dice, and the pilot of the other versions (one player
#              each, its strength and the real cost)
#   2nd time:  once the pilot is done and every version is fine, submits all the rest
#   after that: shows how far it is, and continues tasks that stopped
# Expects the clone jaxmarl_moves (the real game's players) next to this one.
cd "$(dirname "$0")/.." || exit 1
clones="$(cd ../.. && pwd)"
config=configs/dials_catan.yaml
out=runs/dials_catan
stop() { echo "STOPPED: $1. Nothing more was submitted."; exit 1; }
mkdir -p runs
[ -e runs/catan_players ] || ln -s "$clones/jaxmarl_moves/grader_experiments/runs/catan_players" runs/catan_players
for p in 0 1 2 3 4; do
    for f in checkpoint.msgpack config.json; do
        [ -s runs/catan_players/$p/$f ] || stop "missing runs/catan_players/$p/$f"
    done
done
running() { [ -n "$(squeue -h --me -n "$1" </dev/null)" ]; }
echo "finished: $(ls $out/double_dice/player_*/measured.pkl 2>/dev/null | wc -l) of 5 in double_dice," \
    "$(ls $out/*/player_0/trial.json 2>/dev/null | wc -l) of 6 in the pilot," \
    "$(ls $out/*/player_*/measured.pkl 2>/dev/null | wc -l) of 35 in all"
source "../../${VENV:-venv-catan}/bin/activate" || stop "no Python environment"
for name in jax flax optax yaml; do
    python -c "import importlib.util as u, sys; sys.exit(u.find_spec('$name') is None)" </dev/null ||
        stop "$name is missing in the Python environment"
done
export PYTHONPATH="$(cd .. && pwd)"
echo "code: $(cat ../COMMIT)"

# The GPU type on which a task should end first, by the cluster's own estimate of the
# start. Hours and limits are for the longest task.
pick() {  # hours and limit on an A100, hours and limit on a V100S
    best="" first=0
    while read -r partition type hours limit; do
        gpu="-p $partition --gres=gpu:$type:1"
        start=$(sbatch --test-only $gpu --time=$limit:00:00 hpc/dials.sbatch x 2>&1 </dev/null |
            grep -o 'start at [^ ]*' | tail -n 1 | cut -d' ' -f3)
        [ -n "$start" ] || { echo "  $type: no estimate"; continue; }
        end=$(($(date -d "$start" +%s) + hours * 3600))
        echo "  $type: start $start, the longest task ends about $(date -d @$end '+%d %b %H:%M')"
        if [ -z "$best" ] || [ $end -lt $first ]; then first=$end best=$gpu time=$limit; fi
    done <<<"gpu_short,gpu a100 $1 $2
scioi_gpu v100s $3 $4"
    [ -n "$best" ] || stop "no GPU type accepted the job"
}
submit() {  # name, tasks, nice (above 0: other jobs of the same account go first), more
    job=$(sbatch --parsable $best --time=$time:00:00 --nice=$3 --array="$2%5" --job-name=$1 \
        hpc/dials.sbatch $config "${@:4}" </dev/null) || stop "sbatch refused $1"
    echo "$job" >>runs/dials_job.txt
}
versions=(double_dice ten short long known_dice open_cards three_players)

open=""
for p in 0 1 2 3 4; do
    here=$out/double_dice/player_$p
    [ -s $here/measured.pkl ] || grep -qs '"good_enough": false' $here/facts.json || open="$open,$p"
done
if running dials-first; then
    echo "WAIT: double_dice is waiting or running"
elif [ -n "$open" ]; then
    echo "double_dice:"
    pick 5 12 13 24
    submit dials-first "${open#,}" 0
    echo "OK: double_dice is job $job, players ${open#,} ($best)"
fi

open=""
for i in 1 2 3 4 5 6; do
    here=$out/${versions[$i]}/player_0
    [ -s $here/trial.json ] && continue
    # a version whose player failed is not simply tried again
    if grep -s '"good_enough": false' $here/facts.json; then
        cat $here/facts.json
        stop "the pilot's player of ${versions[$i]} did not learn, see the numbers above"
    fi
    open="$open,$((5 * i))"
done
if running dials-pilot; then
    echo "WAIT: the pilot is waiting or running. Paste the same block again when it is done."
elif [ -n "$open" ]; then
    echo "pilot:"
    pick 3 8 6 16
    submit dials-pilot "${open#,}" 1000 pilot
    echo "OK: the pilot is job $job, tasks ${open#,} ($best)"
    echo "Paste the same block again when it is done: then the rest is submitted."
elif running dials; then
    echo "WAIT: the rest is waiting or running"
else
    # few cores, or JAX starts more threads than the login node allows
    cores=$(taskset -pc $$ | sed 's/.*: //' | tr ',' '\n' | sed 's/-.*//' | head -n 2 | paste -sd,)
    JAX_PLATFORMS=cpu nice taskset -c "$cores" python -m gradelab.run_dials $config check \
        </dev/null || stop "the check after the pilot is not fine, see the lines above"
    tasks=$(cat $out/tasks.txt)
    if [ -n "$tasks" ]; then
        echo "the rest:"
        pick 8 20 20 24
        submit dials "$tasks" 1000
        echo "OK: the rest is job $job, tasks $tasks ($best), five at a time"
    else
        echo "ALL DONE: nothing left to submit"
    fi
fi
squeue --me </dev/null
