# JaxMARL fork: S5 contribution

Sinan's fork of `bold-lab-ai/JaxMARL`. Goal: add a resettable **S5** (state space
model) as an alternative to the GRU in the recurrent baselines, get it merged
upstream, then turn the benchmark into a paper.

Alex Rutherford (maintainer) recommended this item. His one condition: validate the
implementation on an environment from the original paper.

Read `s5_notes/plan.md` for the current milestone before starting any work, and
update its checkboxes and log when something is finished.

## How to work with Sinan

- He is learning this area and has to defend every line to the maintainer. Explain
  the reasoning behind non-obvious code. Prefer small, reviewable diffs.
- Do not start the next milestone until he says so.
- Never report a benchmark number that did not come from a run. Give seeds, config
  and commit with every result. Report runs where S5 loses to the GRU too.
- Do not open PRs or issues, or comment, on the upstream repo. Sinan does that.

## Where things are

- `baselines/MAPPO/mappo_rnn.py`, `baselines/IPPO/ippo_rnn.py`: generic recurrent
  baselines. Start here.
- `ScannedRNN` (GRU) is copied into each recurrent script; there is no shared module.
- `baselines/*/config/*.yaml`: Hydra configs, one or more per script.
- `jaxmarl/wrappers/gymnax.py`: `GymnaxToJaxMARL`, a possible route for running a
  single-agent POPGym task through the MARL baselines.
- Reference code: https://github.com/luchris429/popjaxrl (`algorithms/s5.py`,
  `algorithms/ppo_s5.py`, `envs/`). Keep attribution if code is adapted.

## Technical traps

- **Reset order.** `ScannedRNN` clears the state *before* consuming the input at a
  step whose reset flag is set. S5 must do the same.
- **State shape.** GRU carry: one real array `(batch, hidden)`. popjaxrl S5 carry:
  a list with one `complex64` array `(1, batch, P)` per layer.
- **`.squeeze()`.** `mappo_rnn.py` squeezes initial hidden states in the loss
  functions and the update loop. This assumes a GRU carry and would drop S5's
  leading axis. Check every hidden-state use, including minibatch shuffling.
- **State size.** With conjugate symmetry, the stored state is half `S5_SSM_SIZE`.
- **Old JAX.** popjaxrl pins `jax==0.4.7` and uses `np.DeviceArray`, which current
  JAX no longer has. Use a separate virtualenv for it; do not downgrade this repo.
- **Config names differ.** `mappo_rnn.py` reads `HIDDEN_SIZE`; the SMAX config uses
  `GRU_HIDDEN_DIM`. Check each script.

## Commands

```sh
pip install -e ".[dev,algs]"
ruff check . && ruff format --check .
pytest ./tests/ -v -x
python baselines/MAPPO/mappo_rnn_smax.py TOTAL_TIMESTEPS=1e4 WANDB_MODE=disabled
```

CI runs ruff, pyright and pytest on Python 3.11 and 3.12. Use the last command as a
smoke test only: full benchmarks need a GPU and must not be run on CPU.

## Code rules

- Keep the single-file baseline style and the existing GRU behaviour as default.
- S5 must be selectable from config, with no change to existing results.
- Every S5 change needs a pytest test.

## Git

- `origin` = Sinan's fork, `upstream` = `bold-lab-ai/JaxMARL`.
- Develop on `s5-dev`. `CLAUDE.md` and `s5_notes/` live only in the fork.
- The PR branch is made fresh from `upstream/main` and gets only the code, tests,
  configs and README. Never include `CLAUDE.md` or `s5_notes/`.
