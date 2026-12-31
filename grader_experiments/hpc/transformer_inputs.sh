#!/bin/bash
# Gives the transformer runs the players, positions and graders of the S5 runs:
#   bash hpc/transformer_inputs.sh ../../jaxmarl_s5/grader_experiments/runs
# Large files that are only read are linked. Graders and players are copied, so nothing
# in the other clone can change. Stops if something is missing. Can be run again.
set -euo pipefail
from="$(cd "${1:?name the runs folder of the S5 clone}" && pwd)"
cd "$(dirname "$0")/.."
mkdir -p runs
copy() {  # files..., folder. Keeps files that are already there.
    local to="${*: -1}" f
    for f in "${@:1:$#-1}"; do [ -e "$to/${f##*/}" ] || cp "$f" "$to/"; done
}
for p in 0 1 2 3 4; do
    mkdir -p "runs/catan_players/$p"
    copy "$from/catan_players/$p/"{config.json,checkpoint.msgpack} "runs/catan_players/$p/"
    for game in catan hanabi; do
        to="runs/${game}_transformer/player_$p"
        mkdir -p "$to"
        test -s "$from/${game}_s5/player_$p/positions.pkl"
        ln -sfn "$from/${game}_s5/player_$p/positions.pkl" "$to/positions.pkl"
        copy "$from/${game}_s5/player_$p/"graders_{0,1,2}.pkl "$to/"
    done
    copy "$from/hanabi_s5/player_$p/player.msgpack" "$to/"
done
python3 - <<'PY'
import glob
n = len(glob.glob("runs/*_transformer/player_*/graders_?.pkl"))
print(f"{n} of 30 grader files, {len(glob.glob('runs/*_transformer/player_*/positions.pkl'))} of 10 position files")
assert n == 30
PY
