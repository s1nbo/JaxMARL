# 20-seed runs for the pull request

Every job trains 10 seeds, so `SEED` 0 and 1 together give 20. All jobs go through
`benchmark.sbatch ALG TASK RNN SEED`. The 8-seed runs from 2026-12-25 are not reused.

Repeat Previous counts as one of the three environments that `CONTRIBUTING.md` asks for:
the rule only says "environments". It has a single agent, so the other two are partially
observable multi-agent tasks that `ippo_rnn.py` and `mappo_rnn.py` already support. SMAX
would need S5 in two more scripts and Overcooked V2 in one more, so they can follow later.

Times are for one P100. Repeat Previous is scaled from the measured 8-seed IPPO runs (S5
1 h 57 min, GRU 5 h 35 min) by the number of seeds, and doubled for MAPPO, which has two
networks. The grid tasks have never run on this GPU: those times are guesses.

| Task | Algorithm | Memory | Jobs | Hours per job | GPU hours |
|---|---|---|---|---|---|
| repeat_previous | ippo | s5 | 2 | 2.5 | 5 |
| repeat_previous | ippo | gru | 2 | 7 | 14 |
| repeat_previous | mappo | s5 | 2 | 5 | 10 |
| repeat_previous | mappo | gru | 2 | 14 | 28 |
| predator_prey_grid | ippo, mappo | s5, gru | 8 | 1 to 4 | 8 to 32 |
| traffic_junction_grid | ippo, mappo | s5, gru | 8 | 1 to 4 | 8 to 32 |
| Total | | | 24 | | 73 to 121 |

## Trials first
The first is the largest in memory (about 11 of 16 GB), the second is the slowest.

    sbatch s5_notes/hpc/benchmark.sbatch mappo repeat_previous s5 0 TOTAL_TIMESTEPS=655360
    sbatch s5_notes/hpc/benchmark.sbatch mappo repeat_previous gru 0 TOTAL_TIMESTEPS=655360
    sbatch s5_notes/hpc/benchmark.sbatch mappo predator_prey_grid gru 0 TOTAL_TIMESTEPS=819200
    sbatch s5_notes/hpc/benchmark.sbatch mappo traffic_junction_grid gru 0 TOTAL_TIMESTEPS=819200

## All full runs

    for seed in 0 1; do for rnn in s5 gru; do for alg in ippo mappo; do
    for task in repeat_previous predator_prey_grid traffic_junction_grid; do
        sbatch s5_notes/hpc/benchmark.sbatch $alg $task $rnn $seed
    done; done; done; done

Afterwards `~/venvs/jaxmarl/bin/python s5_notes/hpc/benchmark_table.py` prints the table.
