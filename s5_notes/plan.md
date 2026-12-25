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
- [ ] Test: resets at the first step, mid-sequence and several times in a rollout
- [x] Test: one long call equals several short calls with the state carried over
- [ ] Integrate into `mappo_rnn.py` and `ippo_rnn.py`, selectable from config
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

## 5. Paper
- [ ] Question: when does S5 memory help in partially observable MARL?
- [ ] Ask Alex about co-authorship **before** milestone 3 is finished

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
- 2026-12-25: `repeat_previous` environment added (492bb00). Rewards, dones and
  observations are identical to popjaxrl's over 3 episodes per difficulty.
  Reduced CPU run on Hard, commit 492bb00, max over updates of mean episode return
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
