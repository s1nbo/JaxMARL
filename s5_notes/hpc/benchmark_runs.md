# 20-seed runs for the pull request

Every job trains 10 seeds, so `SEED` 0 and 1 together give 20. MAPPO on predator_prey_grid
trains 5 per job, so it needs `SEED` 0 to 3. All jobs go through
`benchmark.sbatch ALG TASK RNN SEED`. The 8-seed runs from 2026-12-25 are not reused.

Repeat Previous counts as one of the three environments that `CONTRIBUTING.md` asks for:
the rule only says "environments". It has a single agent, so the other two are partially
observable multi-agent tasks that `ippo_rnn.py` and `mappo_rnn.py` already support. SMAX
would need S5 in two more scripts and Overcooked V2 in one more, so they can follow later.

Times are for one P100. IPPO on Repeat Previous is scaled from the measured 8-seed runs (S5
1 h 57 min, GRU 5 h 35 min). "From trial" is the trial's time scaled by the number of
updates. It includes compiling, so it is a little too high. The rest are guesses.

| Task | Algorithm | Memory | Jobs | Hours per job | GPU hours |
|---|---|---|---|---|---|
| repeat_previous | ippo | s5 | 2 | 2.5, scaled | 5 |
| repeat_previous | ippo | gru | 2 | 7, scaled | 14 |
| repeat_previous | mappo | s5 | 2 | 5.4, from trial | 11 |
| repeat_previous | mappo | gru | 2 | 13.5, from trial | 27 |
| traffic_junction_grid | mappo | gru | 2 | 2.3, from trial | 5 |
| traffic_junction_grid | mappo | s5 | 2 | 1 to 4, guess | 2 to 8 |
| traffic_junction_grid | ippo | s5, gru | 4 | 1 to 4, guess | 4 to 16 |
| predator_prey_grid | ippo | s5, gru | 4 | 1 to 4, guess | 4 to 16 |
| predator_prey_grid | mappo | s5, gru | 8 (5 seeds each) | 1 to 4, guess | 8 to 32 |
| Total | | | 28 | | 80 to 134 |

## Trials, 2026-12-26
All at commit e2d7604 with 10 seeds from `SEED=0`. They are far too short to say anything
about S5 against the GRU.

| Job | Run | Updates | Time | Result |
|---|---|---|---|---|
| 2253097 | mappo repeat_previous s5 | 10 of 228 | 14 min 8 s | finished |
| 2253098 | mappo repeat_previous gru | 10 of 228 | 35 min 38 s | finished |
| 2253099 | mappo predator_prey_grid gru | 0 | 1 min 19 s | out of memory, 18.03 GiB requested |
| 2253100 | mappo traffic_junction_grid gru | 100 of 2441 | 5 min 40 s | finished |

Memory in GiB, from compiling the full-size runs on a CPU without training. The GPU can
differ, but the two largest that are kept at 10 seeds are close, and one of them ran:

| Task | Algorithm | GRU, 10 seeds | S5, 10 seeds | GRU, 5 seeds | S5, 5 seeds |
|---|---|---|---|---|---|
| predator_prey_grid | mappo | 24.4 | 24.4 | 12.2 | 12.2 |
| predator_prey_grid | ippo | 5.4 | 7.1 | 2.7 | 3.6 |
| traffic_junction_grid | mappo | 7.8 | 11.2 | 3.9 | 5.6 |
| traffic_junction_grid | ippo | 4.1 | 7.4 | 2.1 | 3.7 |
| repeat_previous | mappo | 2.6 | 10.0 (ran) | | |

## All full runs

The 20 jobs that fit with 10 seeds:

    for seed in 0 1; do for rnn in s5 gru; do
        for run in "ippo repeat_previous" "mappo repeat_previous" "ippo traffic_junction_grid" \
            "mappo traffic_junction_grid" "ippo predator_prey_grid"; do
            sbatch s5_notes/hpc/benchmark.sbatch $run $rnn $seed
    done; done; done

The 8 jobs with 5 seeds. They need the version of `benchmark.sbatch` that sets 5 seeds:

    for seed in 0 1 2 3; do for rnn in s5 gru; do
        sbatch s5_notes/hpc/benchmark.sbatch mappo predator_prey_grid $rnn $seed
    done; done

Afterwards `~/venvs/jaxmarl/bin/python s5_notes/hpc/benchmark_table.py` prints the table.
