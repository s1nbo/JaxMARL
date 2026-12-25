# Grader experiments

When is a grader of an unfinished game wrong? A no-memory player plays, positions
are saved mid-game and replayed many times to estimate the true expected outcome,
and graders that may read different amounts of information are compared with it.

Nothing in `jaxmarl/` or `baselines/` is changed.

## Run

From the repository root: `pip install -e ".[algs]" pyyaml pytest`. Then, in this folder:

```sh
pytest -q tests
python -m gradelab.run configs/hanabi_test.yaml   # small CPU check, not a result
python -m gradelab.run configs/hanabi_full.yaml   # sized for a 12 GB GPU, not run yet
```

A stopped run continues where it was. Output: `runs/<name>/report.json` and
`error_by_turn.png`. Delete `runs/<name>` after changing a config.

## Parts

| File | What it does |
|---|---|
| `gradelab/game.py` | The functions a game must offer. Everything else uses only these. |
| `gradelab/check_game.py` | Checks that a game keeps to them. |
| `gradelab/games/hanabi.py` | JaxMARL's Hanabi behind that interface. |
| `gradelab/player.py` | The no-memory player, after `baselines/IPPO/ippo_ff_hanabi.py`. |
| `gradelab/truth.py` | Replays and the true expected outcomes. |
| `gradelab/graders.py`, `gradelab/models/` | The graders. They know no game. |
| `gradelab/evaluate.py`, `gradelab/plot.py` | Error tables, intervals, figure. |

## Graders

`score` (the current score itself), `score_fit` (learned from score and turn),
`position` (what the player sees now), `history_gru` (all it has seen so far),
`full` (what it sees now plus all hands). All but `score` are trained on the same
games, with the same encoder and head.

Hanabi's own observation already carries the hints given for each card and the last
move, so `position` is stronger here than in a game that shows less.

## Two true outcomes

- `hands`: hands stay, the deck is reshuffled. The best a grader that sees all hands can do.
- `view`: the player's own hand is redrawn too. Deals must fit the hints, and count
  by how likely the partner's past moves are under them. The best a grader that has
  seen everything the player has seen can do.

The report also gives `hints`, which leaves the partner's moves out.
`others_moves_matter` is the distance between the two. If it is near zero,
`hints` is good enough. `median_effective_deals` says how many deals carry
the weight in `view`; if it is low, raise `replays.deals`.

Replay noise is subtracted from every error. Intervals are over independently
trained players; with one player, over grader seeds only.

## Wrong verdicts

The report also counts `false_accept` (share of clearly bad positions a grader puts
above the mark) and `false_reject` (share of clearly good positions it puts below).
The mark is `pass_mark` in the config: 0.5 for Catan. Hanabi has no natural mark, so
it is the average true outcome of the same player's positions in the same turn bin.
Positions whose 95% replay interval covers the mark are left out and counted as
`unclear`.

## What the S5 module must provide

The history grader calls its memory exactly as JaxMARL's recurrent baselines call
`ScannedRNN`, so one module can serve both:

- `MyS5()` takes no required arguments. Settings such as state size or number of
  layers need defaults.
- `MyS5.initialize_carry(batch, features)` is static and returns the start state.
  It may be any pytree, for example a list with one complex array per layer.
- `carry, y = MyS5()(carry, (x, resets))`. `x` is `(time, batch, features)`,
  `y` has the same shape, and `resets` is a bool array `(time, batch)`.
- A True reset clears the state **before** that step's input is read.
- Two short calls with the carry passed on give the same output as one long call.

`check_memory` tests all of this. In this folder, with the module importable:

```sh
python -c "from my_package.my_file import MyS5; from gradelab.models.memory import check_memory; check_memory(MyS5)"
```

Then name it in the config:

```yaml
graders:
  memory: {s5: "my_package.my_file:MyS5"}
  names: [score_fit, position, history_gru, history_s5, full]
```

## Catan

`gradelab/games/catan.py` puts the Catan environment behind the same interface.
Graders predict whether the player wins. Players come from
`baselines/IPPO/ippo_ff_catan.py`, which measures their strength; each config says
how to train them.

| Config | What it is |
|---|---|
| `catan_test.yaml` | Small CPU check, not a result |
| `catan_full.yaml` | Main experiment, exact bank counts hidden |
| `catan_bank_counts.yaml` | The same with bank counts shown |

There is no `view` outcome for Catan, only `hands` and `hints` (every deal that fits
what the player saw counts equally, so what the opponent's moves say about their
development cards is left out). Use `hands` to compare graders that see only what
the player sees: the hidden cards add the same amount to the squared error of each,
so differences between them stay correct.
