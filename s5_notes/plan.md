# S5 plan

**Current milestone: 0**

## 0. Read and understand
- [ ] Work through `reading.md` and answer its questions in your own words
- [ ] Derive the reset operator on paper for a 3-step sequence with one reset

## 1. Reproduce the paper
- [ ] Separate virtualenv for popjaxrl, GPU confirmed
- [ ] Short run of `RepeatPreviousEasy` with `--arch s5` and `--arch gru`
- [ ] Full run of `RepeatPreviousHard`, both architectures
- [ ] Save return curves, run times and configs

**Done when:** S5 clearly beats the GRU on `RepeatPreviousHard`, as in the paper.

## 2. Port S5 to JaxMARL
- [ ] Ask Alex the open questions below
- [x] S5 module working on current JAX
- [x] Test: parallel scan gives the same output as a plain step-by-step loop
- [x] Test: resets at the first step, mid-sequence and several times in a rollout
- [x] Test: one long call equals several short calls with the state carried over
- [x] Integrate into `mappo_rnn.py` and `ippo_rnn.py`, selectable from config
- [ ] Validate on the paper environment inside JaxMARL

**Done when:** all tests pass, GRU results are unchanged, and the paper environment
matches milestone 1.

## 3. Benchmark
- [ ] At least 3 environments, at least 20 seeds each (contribution guide)
- [ ] IPPO and MAPPO, S5 against GRU
- [ ] Return with confidence intervals, plus wall-clock time
- [ ] Same tuning effort for both architectures

Candidates: SMAX, Hanabi, Overcooked V2. Choose for partial observability, and check
that memory matters at all by adding a feed-forward baseline.

## 4. Pull request
- [ ] README section, configs, plots
- [ ] Clean branch from `upstream/main`, without `CLAUDE.md` or `s5_notes/`
- [ ] Tick the S5 item in the `CONTRIBUTING.md` roadmap
- [ ] Sinan can explain every changed line

## Open questions for Alex
1. Should S5 be a shared module, or copied into each script like `ScannedRNN`?
2. Should the paper environment be added to JaxMARL, or is a validation result enough?
3. Which scripts should the first PR cover?

## Open questions for Sinan
- Which GPU is available, and does TU cluster access end with exmatriculation?

## Log
- 2026-12-22: project set up, no S5 code yet
- 2026-12-25: S5 layer and `ippo_rnn.py` switch written ahead of milestone 0, at
  Sinan's request. Still open in milestone 2: `mappo_rnn.py`, the paper environment,
  the dedicated reset tests and the questions for Alex. popjaxrl has no licence file,
  so the layer is adapted from lindermanlab/S5 (MIT).
- 2026-12-25: `repeat_previous` environment added (add-repeat-previous). Rewards, dones and
  observations are identical to popjaxrl's over 3 episodes per difficulty.
  Reduced CPU run on Hard, commit add-repeat-previous, max over updates of mean episode return
  (random play is -0.5, perfect is 1):

  | Run | seed 0 | seed 1 |
  |---|---|---|
  | JaxMARL S5 | 0.559 | 0.529 |
  | JaxMARL GRU | -0.471 | -0.464 |
  | popjaxrl S5 (on JAX 0.11.2) | 0.481 | not run |

  Paper, full size, 8 seeds: S5 0.91 ± 0.01, GRU -0.46 ± 0.01. This is **not** a
  reproduction: 2.62M steps instead of 15M, 15 epochs instead of 30, LR 5e-4 instead
  of 5e-5, hidden and SSM size 128 instead of 256, 2 S5 layers instead of 4. S5 was
  still improving when the runs stopped. Overrides on `ippo_rnn_repeat_previous.yaml`:
  `HIDDEN_SIZE=128 S5_SSM_SIZE=128 S5_N_LAYERS=2 UPDATE_EPOCHS=15 LR=5e-4
  TOTAL_TIMESTEPS=2621440 TEST_DURING_TRAINING=False`. Curves in `results/`.
  The full run needs a GPU.
- 2026-12-25: closed the gaps found in a check of the port. `ippo_rnn.py` takes the
  paper's encoder and head sizes from config, `mappo_rnn.py` supports S5, both scripts
  save return curves, and `stateless_cartpole` (with a noisy variant) is added. GRU
  training without the new keys is bit-identical to before in both scripts, and so is
  S5 in `ippo_rnn.py`. With equal weights, `StackedS5` matches popjaxrl's S5 in outputs,
  carry and gradients to a relative error below 1e-6 (4 layers, 300 steps, 25 resets).
  Fixed on the way: `init_hstate.squeeze()` dropped the batch axis when a minibatch had
  a single actor.
- 2026-12-25: small CPU runs, commit save-mappo-curves, `s5_notes/local_checks.sh`, `NUM_SEEDS=3`
  from the config's `SEED`, 1M environment steps, same settings for both, not tuned.
  Mean ± std over seeds of the best update (MMER, as in the paper), and of the average
  over the last 10% of updates:

  | Task | S5 best | GRU best | S5 last 10% | GRU last 10% | S5 time | GRU time |
  |---|---|---|---|---|---|---|
  | Repeat Previous Easy | 0.99 ± 0.00 | 0.69 ± 0.04 | 0.96 ± 0.04 | 0.65 ± 0.04 | 2.7 min | 6.3 min |
  | Repeat Previous Medium | 0.07 ± 0.03 | -0.48 ± 0.00 | 0.05 ± 0.03 | -0.49 ± 0.00 | 3.5 min | 7.3 min |
  | Stateless CartPole Hard | 1.00 ± 0.00 | 1.00 ± 0.00 | 0.98 ± 0.01 | 0.97 ± 0.02 | 3.4 min | 5.8 min |
  | Noisy Stateless CartPole Hard | 0.30 ± 0.02 | 0.30 ± 0.01 | 0.28 ± 0.02 | 0.28 ± 0.00 | 3.4 min | 5.8 min |
  | Predator-prey, IPPO | -0.78 ± 0.01 | -0.81 ± 0.01 | -0.86 ± 0.01 | -0.89 ± 0.01 | 14.1 min | 11.1 min |
  | Predator-prey, MAPPO | -0.81 ± 0.02 | -0.81 ± 0.01 | -0.87 ± 0.01 | -0.87 ± 0.01 | 47.1 min | 44.1 min |
  Time is wall clock for 3 seeds including compilation, with four runs sharing the CPU,
  so it is only a rough guide. With 3 seeds, only the two Repeat Previous gaps are clear.
  These are **not** a reproduction: networks, batches and training are far smaller than
  in the paper. Not ported: Pendulum (needs continuous actions), bsuite memory length
  and the meta-learning experiments.
- 2026-12-25: `s5_notes/hpc/repeat_previous.sbatch` prepared for the TU cluster, only
  tested on a CPU so far.
- 2026-12-26: full-size S5 run on the cluster (Slurm job 2248129, one Tesla P100,
  1 h 57 min). `s5_notes/hpc/repeat_previous.sbatch s5`, unchanged
  `ippo_rnn_repeat_previous.yaml` (Repeat Previous Hard, 15M steps, 228 updates),
  8 seeds split from `SEED=0`. The commit is in the run's `commit.txt` on the cluster,
  not copied here yet; it should be save-mappo-curves, the last one pushed at that time.

  | | S5 | GRU |
  |---|---|---|
  | Ours, best update, mean ± std over 8 seeds | 0.998 ± 0.001 | -0.479 ± 0.010 |
  | Ours, last update, range over seeds | 0.992 to 0.999 | -0.501 to -0.454 |
  | Paper, Table 5, 8 seeds | 0.91 ± 0.01 | -0.46 ± 0.01 |

  S5 solves the task as in the paper, but scores **higher** than the paper, so this is
  not an exact reproduction. The cause is not known. What was checked:
  - Same score: the paper takes the mean episode return of each update, the maximum over
    updates, then mean and std over 8 seeds. So does `summary.py`. Picking the best
    update does not explain the gap, since even the last updates are above 0.99.
  - Same settings as Table 3, and as `run_popgym.py` in popjaxrl for what Table 3 omits.
  - Same environment rules as popjaxrl. On Hard, through the training wrapper, over 384
    episodes: naming the card 64 steps back scores 1.000, random play -0.490, the
    current card -0.514, 63 or 65 steps back -0.508 and -0.491, and the suit seen most
    so far -0.444. All 448 decks differed. So we found no way to score well without memory.
  - Authors' training code against ours, same small settings (Medium, 1M steps, 8 seeds,
    encoder and heads [64, 64], hidden and SSM size 64, 2 S5 layers, 32 envs, 512 steps,
    4 minibatches, 8 epochs, LR 5e-4; popjaxrl 12e5d42 patched to run on current JAX,
    ours at slurm-cpu-device): best update 0.060 ± 0.056 for theirs, 0.110 ± 0.069 for ours. The
    difference is within seed noise, but a small advantage for ours is not ruled out.
  - The paper contradicts itself on size. Its text says S5 has about as many parameters
    as the GRU, but with Table 3 and popjaxrl's settings the S5 memory has 1,053,184
    and the GRU 394,240 (whole networks: 1,186,949 and 528,005).

  Guess, not confirmed: the paper's 0.91 came from a smaller S5 or an older version of
  the code than the one released in October 2023. The test that would show it is
  popjaxrl's own `RepeatPreviousHard` at full size on the GPU (milestone 1). If it also
  gives about 1.0, the gap is between the paper and its released code, not in our port.
  The size difference also matters for the S5 against GRU comparison itself.
- 2026-12-26: `s5_notes/hpc/popjaxrl.sbatch` prepared to run popjaxrl's own S5 at full size
  on the cluster, from a separate clone with none of its code in this repo. It uses our
  environment (JAX 0.12.2), not the versions popjaxrl pins, so a difference caused by
  JAX versions would not show. Only tested on a CPU with 1 seed and 1 or 2 updates.
- 2026-12-26: full-size GRU run finished (Slurm job 2248130, same script with `gru`, same
  settings and seeds as the S5 run, commit also in its `commit.txt`). The scores are in the
  table above. The GRU stays near random play (-0.49), as in the paper (-0.46 ± 0.01), so
  S5 clearly beats it here. It took 5 h 35 min against 1 h 57 min for S5, about 2.9 times
  as long; the paper reports more than 6 times, on other hardware. Still open: why our S5
  scores above the paper's 0.91.
- 2026-12-26: scope of the first pull request: S5 plus Repeat Previous, as Alex asked for S5
  with one environment from the original paper. CartPole stays out. The text is in
  `pr_draft.md`, the missing 20-seed runs in `hpc/benchmark_runs.md`. Trial of the change
  on upstream `main` (3f4f3d3): 24 files, +736 -52, ruff and pyright clean, GRU training
  unchanged in both scripts. No PR branch exists yet.
  MAPPO on Repeat Previous Easy, small CPU run (3 seeds from `SEED=0`, 1M steps, hidden and
  SSM size 64, 2 S5 layers, code of mappo-repeat-previous), best update: S5 0.999 ± 0.000, GRU 0.983 ± 0.006.
- 2026-12-26: four benchmark trials on the cluster (jobs 2253097 to 2253100, commit e2d7604).
  MAPPO on Repeat Previous (S5 and GRU) and on traffic junction (GRU) ran through. MAPPO on
  predator-prey with the GRU ran out of memory with 10 seeds, so that setting now runs 5
  seeds per job, 4 jobs per memory type. Not tried on the GPU yet. Times, memory and the
  job commands are in `hpc/benchmark_runs.md`.
