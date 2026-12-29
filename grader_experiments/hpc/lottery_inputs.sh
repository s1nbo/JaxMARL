#!/bin/bash
# Links the players and positions of the plain Overcooked run into the lottery runs, which
# differ only in what the graders learn from. From grader_experiments:
#   bash hpc/lottery_inputs.sh /path/to/other/clone/grader_experiments/runs/overcooked_full
set -euo pipefail
from="$(cd "${1:?name the folder of the plain run}" && pwd)"
for prize in 2 10; do
    for p in 0 1 2 3 4; do
        to="runs/overcooked_lottery$prize/player_$p"
        mkdir -p "$to"
        for file in player.msgpack positions.pkl; do
            [ -s "$from/player_$p/$file" ] || { echo "missing: $from/player_$p/$file"; exit 1; }
            ln -sf "$from/player_$p/$file" "$to/$file"
        done
    done
done
echo "linked the players and positions of $from"
