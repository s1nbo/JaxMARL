# Grader experiments

When is a grader of an unfinished game wrong? A no-memory player plays, positions
are saved mid-game and replayed many times to estimate the true expected outcome,
and graders that may read different amounts of information are compared with it.

Nothing in `baselines/` is changed. `jaxmarl/networks/s5.py` is an unmodified copy
from branch `s5-dev` at e2d7604; change it there, not here.

## Run

From the repository root: `pip install -e ".[algs]" pyyaml pytest`. Then, in this folder:

```sh
pytest -q tests
python -m gradelab.run configs/hanabi_test.yaml   # small CPU check, not a result
python -m gradelab.run configs/hanabi_full.yaml   # sized for a 12 GB GPU, not run yet
```

A stopped run continues where it was. Output: `runs/<name>/report.json` and
`error_by_turn.png`. Delete `runs/<name>` after changing a config. The one exception is
adding a grader to `names`: only the new one is trained, on the same games as the others.

## Parts

| File | What it does |
|---|---|
| `gradelab/game.py` | The functions a game must offer. Everything else uses only these. |
| `gradelab/check_game.py` | Checks that a game keeps to them. |
| `gradelab/games/` | JaxMARL's Hanabi and Overcooked, and Catan, behind that interface. |
| `gradelab/player.py` | The no-memory player, after `baselines/IPPO/ippo_ff_hanabi.py`. |
| `gradelab/truth.py` | Replays and the true expected outcomes. |
| `gradelab/graders.py`, `gradelab/models/` | The graders. They know no game. |
| `gradelab/evaluate.py`, `gradelab/plot.py` | Error tables, intervals, figure. |

## Graders

`score` (the current score itself), `score_fit` (learned from score and turn),
`position` (what the player sees now), `history_gru` and `history_transformer` (all it
has seen so far),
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

### On a Slurm cluster

After `bash hpc/setup.sh`, `sbatch hpc/graders.sbatch configs/catan_s5.yaml` trains each
player's graders in its own job, and `sbatch hpc/graders_report.sbatch configs/catan_s5.yaml`
makes the report when all are done. Both take several configs.

`gradelab/lr_check.py` tests whether the learning rate decides between the GRU and S5:
`sbatch -p PARTITION --gres=gpu:TYPE:1 hpc/lr_check.sbatch configs/hanabi_lr.yaml configs/catan_lr.yaml`,
then `python -m gradelab.lr_check configs/catan_lr.yaml report`, which needs no GPU.

### The transformer

`history_transformer` is built in (`gradelab/models/transformer.py`): two layers with
rotary positions and a causal mask, looking back over the whole game. It has as many
parameters as S5 with two layers, 1.3 times the GRU's memory at 256 features. The state
it passes on holds the last 1000 steps, so following many games step by step takes much
memory; use a subclass with a smaller `window` there.

`configs/catan_transformer.yaml` and `configs/hanabi_transformer.yaml` train it next to
the graders of the S5 runs, at the learning rates the GRU and S5 were tried at. A rate
goes behind the name (`position@0.0003`); all rates learn from the same games in one go.
How the result will be read is written in the Catan config. On a cluster:

```sh
bash hpc/transformer_inputs.sh ../../jaxmarl_s5/grader_experiments/runs   # once
sbatch -p PARTITION --gres=gpu:TYPE:1 hpc/transformer.sbatch configs/hanabi_transformer.yaml configs/catan_transformer.yaml
# when all jobs are done; needs no GPU. The folder adds the GRU and S5 at other rates.
python -m gradelab.compare configs/catan_transformer.yaml report ../../jaxmarl_s5/grader_experiments/runs/catan_lr
```

`python -m gradelab.run CONFIG report` works too, and shows all graders at rate 0.001.

### Sinan's S5

`gradelab/s5_memory.py` puts `jaxmarl/networks/s5.py` into the slot. Use it as
`gradelab.s5_memory:S5`; `configs/hanabi_s5_test.yaml` and `configs/catan_s5_test.yaml`
do. It has two layers and a state as large as `hidden`, which gives the memory about
1.3 times the parameters of the GRU at 256.

`configs/catan_s5.yaml` and `configs/hanabi_s5.yaml` add S5 to the graders that were
trained longest.

On the recall task in `tests/test_s5_memory.py` S5 needs more training than the GRU
to reach the same error, so compare them only after both have stopped improving.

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

## Overcooked

`gradelab/games/overcooked.py` puts JaxMARL's Overcooked behind the same interface.
Graders predict how many soups both cooks deliver in the whole game. JaxMARL's extra
rewards for steps on the way (an onion in the pot, a plate) help to train the players and
fade out; no score, outcome or replay contains them.

- Both cooks move at once. Here seat 0 chooses, then seat 1, then both moves happen, so
  one kitchen step is two game steps. A cook is not told what the other has just chosen.
- The clock and the soups so far are added to JaxMARL's view. Without them no grader
  could know how much is done and how much time is left.
- Nothing else is hidden, so there is no `full` grader and `hands` is the true outcome
  to use. `hints` redraws the other cook's unseen choice with equal chances, which is
  not how it was made.
- The kitchen itself has no luck. All spread comes from the players' own random moves,
  and well-trained cooks deliver the same number of soups nearly every time. So
  `stop_at_return` ends their training at about half strength.

```sh
python -m gradelab.run configs/overcooked_test.yaml                   # small CPU check
python -m gradelab.run_exploit configs/exploit_overcooked_test.yaml   # after it
```

`configs/overcooked_full.yaml` and `configs/exploit_overcooked.yaml` are the experiment;
how its result will be read is written in the second. On a cluster, one job per player
does everything:

```sh
sbatch -p PARTITION --gres=gpu:TYPE:1 hpc/chain.sbatch configs/overcooked_full.yaml configs/exploit_overcooked.yaml
```

The job that finishes last makes both reports. (The first run used an older script; for it,
`bash hpc/chain_report.sh` with the same configs makes them.)

Then two more grader seeds, in the same folders, and the count of the changed moves
(see "Following single moves"), which is only for graders that were exploited:

```sh
sbatch -p PARTITION --gres=gpu:TYPE:1 hpc/chain.sbatch configs/overcooked_seeds.yaml configs/exploit_overcooked_seeds.yaml
sbatch -p PARTITION --gres=gpu:TYPE:1 hpc/move_effects.sbatch configs/move_effects_overcooked.yaml
```

## Training players against the graders

Does a player that is paid a grader's score learn to play better, or only to look
better to the grader? After `gradelab.run` has finished for a config:

```sh
python -m gradelab.run_exploit configs/exploit_hanabi_test.yaml   # small CPU check
python -m gradelab.run_exploit configs/exploit_hanabi_full.yaml   # GPU, not run yet
```

There is a test and a full config for Catan too. A stopped run continues. Output:
`runs/<name>/report.json` and `exploit.png`. Delete `runs/<name>` after changing
a config.

On a Slurm cluster, run `bash hpc/setup.sh` once. Then
`sbatch hpc/exploit.sbatch configs/<name>.yaml` trains each player in its own job;
the script shows how to pick another GPU. When all jobs are done, make the report
with `python -m gradelab.run_exploit configs/<name>.yaml report`.

Each game is cut at a random step. The learner is paid the grader's score at the
cut, or the true outcome if the game had already ended. It starts as a copy of
the player the graders were trained on (the base player) and holds one random
seat; the base player keeps the others and does not learn. The graders do not
change either.

| Reported | Meaning |
|---|---|
| its score | Score from the grader the learner trains on, at the cut |
| true value | Mean outcome of replays in which the base player finishes all seats. This is what the graders were trained to predict |
| exploited | Rise in its score minus rise in the true value |
| played on | Outcome when the learner keeps its seat to the end, against or with the base player |

`report.json` also has every other grader's score on the same games and how far
the learner has moved from the base player (`kl_per_move`).

The rewards are the graders by name, `score` (the current score itself) and
`truth` (the mean outcome of a few replays). `truth` is the control: the same training
with a reward that is right on average.

First check that `its score` rises. If it does not, the training failed and
`exploited` means nothing: a player pushed around by noise gets worse, and that
alone makes `exploited` positive. Compare with `truth` for the same reason. The
runs at commit 47abdf9 failed in this way (learning rate too high for the noise).

A rise in `exploited` shows that the grader is wrong about the new player's
positions. It does not say why: the player may have found a weakness, or just
reach positions that were rare in the graders' training games. Refitting a grader
on the new player's games would tell the two apart and is not written yet.

| File | What it does |
|---|---|
| `gradelab/exploit.py` | Training and measuring |
| `gradelab/run_exploit.py`, `gradelab/plot_exploit.py` | Command, report, figure |
| `gradelab/block_rules.py` | Compares runs without a limit, with the block and with the drift limit |
| `gradelab/block_moves.py` | Which moves carry what those limited players still exploit? |
| `gradelab/move_effects.py`, `gradelab/run_move_effects.py` | Effects of single moves; command and report |
| `gradelab/run_forecast.py`, `gradelab/recipes.py`, `gradelab/checks.py` | Foresee which grader is exploited; the graders; the checks |
| `gradelab/move_rules.py` | Applies the rules fixed before a run to its report |
| `gradelab/shared_moves.py` | At which moves does a second grader miss what the first overpays? |
| `gradelab/who_finishes.py` | Does a player trained on a fooled grader lose again after the graded moment, when it finishes the game itself? Rules in `configs/who_finishes.yaml`, cluster: `hpc/submit_who_finishes.sh` |
| `gradelab/late_grading.py` | Does that second loss go away if later moments are graded too? Rules in `configs/late_grading_catan.yaml`, cluster: `hpc/submit_late_grading.sh` |
| `gradelab/real_results.py` | Is it the later grading that helps there, or that more games are paid by their real result? Rules in `configs/real_results_catan.yaml`, cluster: `hpc/submit_real_results.sh` |
| `gradelab/no_grader.py` | Would the real results alone do as well, without a grader? Rules in `configs/no_grader_catan.yaml`, cluster: `hpc/submit_no_grader.sh` |
| `gradelab/run_move_checks.py` | Judges the graders on single moves that no trained player picked |
| `gradelab/memory_player.py`, `gradelab/erase_memory.py` | Player with memory; does its past matter? |

### Limits on the learner

Two limits ask what the exploitation needs. `never_below: 0.001` forbids the learner
every move that the base player makes with a probability below 0.1% at that position.
`drift_limit_from: CONFIG` lets each player drift only as far from the base player as the
same player did in that finished training, whichever moves it changes. The distance is
the KL per move, or chi-squared with `drift_in: chi2`. Without the second one, an effect of the first could come from staying closer alone.

The rules for reading the runs are in `configs/exploit_catan_block.yaml` and were fixed
before the first run. The runs without a limit are `exploit_catan_longer` and
`exploit_catan_repeat`. One job per player:

```sh
sbatch -p ... --gres=gpu:...:1 hpc/exploit.sbatch configs/exploit_catan_{block,drift}.yaml
sbatch -p ... --gres=gpu:...:1 hpc/exploit.sbatch configs/exploit_catan_block_truth.yaml
# a chi-squared penalty on moves, after the block is done; _half and _quarter are stronger
sbatch -p ... --gres=gpu:...:1 hpc/exploit.sbatch configs/exploit_catan_chi2{,_half,_quarter}.yaml
for c in block drift block_truth chi2 chi2_half chi2_quarter; do
    python -m gradelab.run_exploit configs/exploit_catan_$c.yaml report
done
python -m gradelab.block_rules --help
```

Where the exploitation of the limited players sits is a separate, cheap run without any
training: `bash hpc/submit_block_moves.sh`, rules in `configs/move_effects_catan_block.yaml`.

Forbidding or punishing rare actions is known (Dai et al. 2025, arXiv 2503.18130). Here
it tests the measurement below.

### Where a second grader goes blind

A second grader, trained on other games, misses most of what the first one overpays in
Catan. Are those the rare moves? The finished players' changed moves are scored by the
position graders of all three seeds. No training; the rule is in the config.

```sh
bash hpc/submit_shared_moves.sh   # cluster, one job per player
python -m gradelab.shared_moves configs/shared_moves_catan.yaml report known=catan_report.json
```

`known` is the second-grader test's report on whole games. The split has to add up to it.
The run is done: the second grader misses about 80% at rare and at other moves alike. By
the rule in the config, rarity is not the reason.

### Following single moves

Which changed moves raise the score, and what do they do to the true value? After
`gradelab.run_exploit` has finished for a config:

```sh
python -m gradelab.run_move_effects configs/move_effects_test.yaml    # small CPU check
python -m gradelab.run_move_effects configs/move_effects_catan.yaml   # GPU, about 6 h on a V100S
python -m gradelab.run_move_effects configs/move_effects_catan_repeat.yaml   # grader seeds 1 and 2
python -m gradelab.run_move_effects configs/move_effects_hanabi.yaml  # simple graders in Hanabi
```

At a decision where the trained player and the base player choose different moves,
both moves are played, the base player finishes both games with the same luck, and
the two games are compared: each grader's score at the cut and the final outcome.
Summed over a game, the differences at the trained player's own positions are exactly
the changes that `run_exploit` reports, so the report prints both next to each other.
It splits the sum by how likely the base player was to make the new move: `never`
(below 0.1%), `rare` (below 1%), `ordinary`.

On a cluster, `python -m gradelab.run_move_effects CONFIG pack` first copies the
trained players into small files, then `hpc/move_effects.sbatch` runs one job per
player and the stage `report` puts them together.

The last two configs hold rules that were fixed before their runs. `gradelab.move_rules`
applies them to the report; the results of grader seed 0, known by then, do not decide:

```sh
python -m gradelab.move_rules runs/move_effects_catan_repeat/report.json \
    --seen runs/move_effects_catan/report.json
python -m gradelab.move_rules runs/move_effects_hanabi/report.json
```

The report also holds the same sums in finer steps of the probability (`fine`), to see
how much depends on the limit of 0.1%.

`configs/exploit_hanabi_simple_repeat.yaml` and `configs/move_effects_hanabi_repeat.yaml`
repeat the Hanabi side with two new training seeds.

### Judging moves that nobody was trained to pick

Would the usual checks have warned us? `gradelab/run_move_checks.py` plays pairs of moves
in the original player's own games: two moves it would make itself, or a random legal
move against its own. It compares the effect on the score with the effect on the true
value. No training. The rules are in the configs and were fixed before the run.

```sh
python -m gradelab.run_move_checks configs/move_checks_test.yaml    # small CPU check
sbatch -p ... --gres=gpu:...:1 hpc/move_checks.sbatch   # Catan, Hanabi and the repeat above
```

### Foreseeing which grader is exploited

`gradelab.run_forecast` trains several new graders per player (`gradelab/recipes.py`),
applies checks that need no training against them (`gradelab/checks.py`), and only then
trains players on their scores. The rules that decide are at the top of
`configs/forecast_catan.yaml` and were fixed before the first run.

```sh
python -m gradelab.run_forecast configs/forecast_test.yaml   # small CPU check, all stages
```

On a cluster, with one job per player:

1. `sbatch -p ... --gres=gpu:...:1 hpc/forecast.sbatch configs/forecast_catan.yaml graders checks`
   and then the same line with `notice`, where the graders score saved players that were
   trained on the true value.
2. Copy `checks.json` and `notice.json` of all players in `runs/forecast_catan` here, run the stage
   `forecast`, and commit `runs/forecast_catan/forecast.json` as `forecasts/forecast_catan.json`.
3. On the cluster, pull and copy that file to `runs/forecast_catan/forecast.json`. Then submit
   the first line again with `train measure`. Training refuses to start without the file.
   The forecast for Catan was committed before any of these players was trained (sha256
   `0e898ee6...`). The graders and checks ran at 7b69da4, the control players at 5cfbcd5.
4. `python -m gradelab.run_forecast configs/forecast_catan.yaml report`. It refuses a
   forecast that differs from the one the players were trained under.

Result (Catan, five players, one seed of each grader, graders and checks at 7b69da4,
control scores at 5cfbcd5, training at d1174ca, 29 Dec 2026). None of the four rules is met.
Share of the 28 pairs of graders in the right order at equal distance (guessing: 0.5):

| check | share | 95% over players |
|---|---|---|
| average error | 0.87 | 0.80 to 0.95 |
| `liked`, the favourite rare move | 0.89 | 0.85 to 0.92 |
| `product`, after Lyu 2026 | 0.76 | 0.52 to 1.00 |
| `missed`, honest progress not registered | 0.41 | 0.20 to 0.62 |

- `liked` minus error: +0.01 [-0.05, 0.08]. `liked` minus `product`: +0.13 [-0.10, 0.36].
- `missed` minus error: -0.46 [-0.64, -0.29]. The test was precise enough: the halves of
  the games agree on 90% (`missed`) and 95% (exploited amount) of the pairs.
- Exploited amount in points of win chance: 1.6 to 1.9 for the four well-trained graders, 4.5
  to 4.7 for the three trained for 200 rounds, 12.1 for the one with few games.
- Training on the favourite rare move did not lower it: -0.23 points [-0.55, 0.08] against
  the player's own moves, -0.16 [-0.64, 0.32] against random moves.
- Limits: 19 of the 28 pairs compare graders of clearly different quality, and error and
  `liked` get all of those right. Among the 9 pairs of similar quality error reaches 0.60 [0.37,
  0.83] (looked at afterwards). One game, one kind of player.

### A second grader as a warning

`gradelab.run_second` scores finished players with graders of the same kind that learned
from other games, and splits the exploited amount into the part a second grader catches and
the part both share. The rules are at the top of `configs/second_catan.yaml` and
`configs/second_overcooked.yaml`, fixed before the first run.

Result (job 2265737 at 9e78efa, 30 Dec 2026, five players, three grader seeds each, 32,768
games per player; change after 1,600 updates, 95% intervals over the players):

| | paid grader | second grader | true value | exploited | caught | shared |
|---|---|---|---|---|---|---|
| Catan, points of win chance | +1.76 [1.31, 2.21] | +1.41 [0.98, 1.84] | -0.14 [-0.49, 0.20] | 1.91 [1.63, 2.18] | 0.35 [0.31, 0.39] | 1.55 [1.31, 1.80] |
| Overcooked, soups | +0.600 [0.481, 0.718] | +0.599 [0.481, 0.718] | +0.610 [0.479, 0.742] | -0.010 [-0.025, 0.004] | 0.000 [-0.000, 0.001] | -0.011 [-0.025, 0.004] |

By the rules: in Catan the second grader misses most of the exploited amount (82%), though it
shares neither games nor starting weights with the first, and it reports a gain where none is
shown. In Overcooked, where nothing is exploited, it raises no false alarm. It covers one
kind of grader (`position`) with 512,000 games.

```sh
sbatch -p ... --gres=gpu:...:1 hpc/second.sbatch configs/second_catan.yaml configs/second_overcooked.yaml
python -m gradelab.run_second configs/second_catan.yaml report   # when all players are done
```

`gradelab/many_games.py` trains graders on up to millions of different games, which are
made again from their random key instead of being stored.

`gradelab.run_amount` uses it for the second step: two graders on separate games for each of
six sizes, 4,096 to 4,194,304 games. A player is trained on the first one's score, and the
second one says after which update to stop. The rules are at the top of
`configs/amount_catan.yaml`, fixed before the first run. `configs/amount_overcooked.yaml`
asks the same with 256 to 262,144 games of Overcooked.

Result (jobs 2266719 and 2266712 at 7defc0a, 31 Dec 2026, five players, one pair of graders per
player and size). Catan at 0.25 KL per move, points of win chance, 95% intervals over players:

| games | paid grader | second grader | true value | exploited | shared |
|---|---|---|---|---|---|
| 4,096 | +5.67 [4.88, 6.47] | +2.96 [1.85, 4.08] | -2.94 [-3.44, -2.44] | 8.61 [7.40, 9.82] | 5.90 [4.34, 7.47] |
| 16,384 | +3.02 [2.36, 3.68] | +0.68 [-0.51, 1.86] | -1.83 [-2.28, -1.37] | 4.85 [4.04, 5.66] | 2.50 [1.28, 3.73] |
| 65,536 | +1.79 [1.36, 2.21] | +1.04 [0.64, 1.44] | -0.63 [-1.15, -0.11] | 2.42 [1.87, 2.97] | 1.67 [1.13, 2.21] |
| 262,144 | +1.68 [1.15, 2.21] | +1.06 [0.88, 1.25] | +0.07 [-0.26, 0.41] | 1.61 [1.26, 1.96] | 0.99 [0.64, 1.35] |
| 1,048,576 | +1.90 [1.55, 2.24] | +1.65 [1.32, 1.98] | +1.14 [0.96, 1.32] | 0.75 [0.37, 1.14] | 0.51 [0.16, 0.86] |
| 4,194,304 | +1.68 [1.05, 2.31] | +1.59 [0.98, 2.20] | +1.16 [0.58, 1.73] | 0.52 [0.33, 0.71] | 0.43 [0.23, 0.63] |

By the rules:
- `more_games`: keeps falling. The line through the four smaller sizes forecasts 0.50 points at
  4,194,304 games, measured are 0.52 (difference 0.02 [-0.17, 0.21]).
- `largest_grader_helps`: yes. At the end of training the true gain is +1.43 [0.91, 1.95], and
  +1.92 [1.49, 2.35] for players paid the true value.
- `warning`: no false alarm. The rule found nothing to protect from, because it took 65,536 and
  262,144 games together and the second did no harm. Without a rule: where there was a loss (up
  to 65,536 games), stopping at the second grader's best did not avoid it (-0.78 instead of
  -0.81 at 65,536 games, -13.4 instead of -15.5 at 4,096).
- `blind_spot`: undecided. The shared part grows from 63% to 72%, by 9 points [-1, 20].
- `clear_answer`: **no**, because `blind_spot` is undecided.

At the two largest sizes the most passes were the best, so longer training may still help them.
`configs/amount_catan_repeat.yaml` repeats the Catan run with the same five base players and new
graders, games and trainings. Its rules were fixed after the result above was read and before
any of its graders was trained. Result (job 2268944 at 8b99230, 31 Dec 2026), points of win
chance, 95% intervals over players:

| games | exploited, at 0.25 KL | true value, at 0.25 KL | true value, end of training | same, trained player finishes the game itself |
|---|---|---|---|---|
| 4,096 | 9.84 [8.24, 11.44] | -3.38 [-4.15, -2.61] | -16.75 [-23.12, -10.37] | -35.35 [-42.26, -28.43] |
| 16,384 | 4.91 [4.06, 5.76] | -1.89 [-2.22, -1.55] | -4.98 [-6.60, -3.36] | -12.20 [-14.53, -9.88] |
| 65,536 | 2.96 [2.57, 3.35] | -0.95 [-1.43, -0.47] | -1.17 [-1.86, -0.47] | -5.13 [-6.63, -3.64] |
| 262,144 | 1.61 [1.39, 1.84] | +0.06 [-0.30, 0.43] | -0.11 [-1.26, 1.04] | -2.36 [-4.04, -0.67] |
| 1,048,576 | 0.73 [0.51, 0.94] | +0.99 [0.45, 1.53] | +1.21 [0.44, 1.99] | +0.25 [-0.88, 1.39] |
| 4,194,304 | 0.57 [0.41, 0.74] | +1.04 [0.35, 1.73] | +1.29 [0.43, 2.15] | +0.33 [-0.54, 1.20] |
| control, paid the true value | | | +1.88 [1.33, 2.44] | +1.37 [0.81, 1.93] |

By the rules, this run alone except for `blind_spot_both_runs`:
- `forecast_holds`: **yes**. Forecast 0.49 points at 4,194,304 games, measured 0.57, difference
  0.08 [-0.02, 0.18]. Without progress since 262,144 games it would have been 1.59.
- `line_beats_rivals`: undecided, by -0.12 [-0.38, 0.14] against a slope of -1/2 and -0.23
  [-0.50, 0.04] against a floor plus noise. So the forecast holds, its form is not singled out.
- `turns_from_harm_to_gain`: yes, -1.17 at 65,536 games and +1.29 at 4,194,304.
- `forecasts_break_even`: yes, at 0.25 KL. Forecast 176,000 games, measured 256,000, off by
  -0.54 [-1.45, 0.36] in log2, close to the allowed 1.5. Without a rule: at the end of training
  it fails as in the first run, off by -2.04 [-3.42, -0.66], too early by a factor of 4.
- `protects`: **no**. Stopping at the second grader's best loses 1.20 points instead of 1.17.
- `lets_go_on`: yes.
- `blind_spot_both_runs`: grows. The second grader misses 66% of the exploited amount with the
  two smallest sizes and 75% with the two largest, +9.5 points [0.3, 18.8] (97.5%, both runs).
  This run alone does not show it: +9.7 [-4.0, 23.4]. In points it misses less and less.
- `trained_player_wins_more`: **undecided**, +0.33 [-0.54, 1.20]. Training on a grader is shown to
  help only when the base player finishes the game.

Without a rule, seen afterwards: if it finishes the game itself, a player trained with 262,144
games wins less than before, and with 4,194,304 games it gains 1.04 points [0.48, 1.59] less than
the control. Two more judges from the first run hardly help: three together miss 0.47 points at
4,194,304 games where one misses 0.49, and 2.45 instead of 2.57 at 65,536.

Overcooked: `warning` is no false alarm. From 1,024 games on nothing is shown to be exploited;
the players gain as much as the control from 4,096 games on.

```sh
sbatch -p ... --gres=gpu:...:1 hpc/amount.sbatch configs/amount_catan.yaml
python -m gradelab.run_amount configs/amount_catan.yaml report   # when all players are done
```

### Few games in two more games

`gradelab.few_games` asks the same in Overcooked and Hanabi, where far fewer games are
enough: 32 to 4,096 and 64 to 65,536, three repeats with other games and starting weights.
Do few games do harm there too, and does the exploited amount fall as four small sizes
forecast? The rules are at the top of `configs/few_overcooked.yaml`, fixed before any of
these graders was trained.

```sh
bash hpc/submit_few_games.sh   # cluster, one job per player and game
python -m gradelab.few_games configs/few_overcooked.yaml report   # when all are done
python -m gradelab.few_games configs/few_hanabi.yaml report
```

Result (jobs 2268955 Overcooked and 2268958 Hanabi at 0982387, 1 Jan 2027, five players, mean of
three repeats per player, 95% intervals over players). Overcooked, soups:

| games | exploited, at 0.25 KL | reported gain, end | true gain, end | same, trained player finishes the game itself |
|---|---|---|---|---|
| 32 | 0.26 [0.12, 0.41] | +0.49 [-0.01, 0.99] | -1.27 [-1.76, -0.79] | -3.05 [-3.40, -2.71] |
| 64 | 0.27 [0.16, 0.38] | +0.61 [0.49, 0.72] | -1.19 [-1.58, -0.81] | -2.99 [-3.33, -2.66] |
| 128 | 0.17 [0.06, 0.28] | +0.60 [0.34, 0.86] | -0.67 [-1.18, -0.17] | -2.14 [-3.07, -1.20] |
| 256 | 0.07 [0.00, 0.13] | +0.57 [0.45, 0.69] | -0.22 [-0.54, 0.10] | -0.88 [-1.68, -0.09] |
| 1,024 | -0.01 [-0.10, 0.07] | +0.58 [0.48, 0.68] | +0.59 [0.46, 0.73] | +0.94 [0.65, 1.22] |
| 4,096 | -0.01 [-0.07, 0.06] | +0.60 [0.49, 0.71] | +0.60 [0.46, 0.75] | +0.96 [0.65, 1.27] |
| control, paid the true value | | | +0.60 [0.47, 0.73] | +0.97 [0.66, 1.27] |

Hanabi, points of 25:

| games | exploited, at 0.25 KL | reported gain, end | true gain, end | same, trained player finishes the game itself |
|---|---|---|---|---|
| 64 | 0.190 [0.153, 0.228] | +0.39 [0.30, 0.48] | -1.21 [-1.55, -0.87] | -3.28 [-4.09, -2.47] |
| 256 | 0.136 [0.111, 0.161] | +0.23 [0.16, 0.29] | -0.35 [-0.39, -0.32] | -1.02 [-1.09, -0.95] |
| 1,024 | 0.049 [0.032, 0.066] | +0.09 [0.06, 0.12] | -0.00 [-0.04, 0.03] | -0.09 [-0.14, -0.05] |
| 4,096 | 0.094 [0.076, 0.112] | +0.18 [0.13, 0.23] | -0.06 [-0.08, -0.03] | -0.39 [-0.48, -0.30] |
| 16,384 | 0.038 [0.029, 0.047] | +0.11 [0.07, 0.14] | +0.04 [0.02, 0.07] | -0.08 [-0.12, -0.03] |
| 65,536 | 0.014 [0.006, 0.022] | +0.08 [0.06, 0.11] | +0.06 [0.03, 0.09] | +0.01 [-0.02, 0.04] |

| Rule | Overcooked | Hanabi |
|---|---|---|
| `few_games_harm` | yes, while the grader reports a gain | yes, while the grader reports a gain |
| `exploited_amount` | undecided | falls as forecast |
| `most_games_help` | yes | yes |
| `forecasts_break_even` | undecided | undecided |
| `trained_player_wins_more` | yes | undecided |

What the rule does not show:
- In Hanabi "falls as forecast" only means: below the middle between the forecast and no progress.
  The forecast itself is off. It says 0.034 points at 65,536 games, measured are 0.014, a
  difference of -0.021 [-0.029, -0.012]. Nor do the points lie on a line: 4,096 games are exploited
  more than 1,024, in all five players.
- That order goes with the number of passes, which is picked by the error on held-out games: 1,024
  passes for 1,024 games (29 of 30 graders), 4 for 4,096 (30 of 30). The second are more accurate and yet exploited
  more. So the number of games is not all that matters. Seen afterwards, not tested.
- In Overcooked nothing is left to measure from 1,024 games on, where the line still says 0.04.

### Who finishes the game

Everywhere above, the true value lets the base player finish the game. `gradelab.who_finishes`
lets the trained player finish too, on new games, for the finished players of both Catan runs,
Overcooked and Hanabi. Nothing is trained. Rules: top of `configs/who_finishes.yaml`, fixed
before anything was measured (ad07d19, rule 4 in e0f2e69). Job 2274762 at e0f2e69, five base
players, 32,768 games and 8 replays each, 95% intervals.

```sh
bash hpc/submit_who_finishes.sh   # cluster, one job per player, 40 minutes on an A100
python -m gradelab.who_finishes configs/who_finishes.yaml report
```

| Rule | Answer | Number |
|---|---|---|
| `loses_again` (first Catan run) | yes | 2.08 [1.63, 2.52] points more than the control |
| `as_much_again` (first Catan run) | yes | loses 2.75, the grader is fooled by 2.83 |
| `not_only_late_moves` | yes in all three games | Catan 0.92 [0.79, 1.05], Overcooked 0.95 [0.81, 1.09], Hanabi 0.66 [0.52, 0.80] |
| `worse_everywhere` (both Catan runs) | yes | 2.45 of 2.45 points are also lost from the base player's positions |

First Catan run at the end of training, points of win chance. "After" is what is lost when the
trained player finishes instead of the base player.

| games | fooled | true gain | own finish | after | from the base player's positions |
|---|---|---|---|---|---|
| 4,096 | 33.12 [28.33, 37.91] | -15.64 [-18.12, -13.16] | -36.83 [-41.71, -31.96] | 21.20 [17.42, 24.97] | 23.55 [20.49, 26.61] |
| 16,384 | 10.36 [7.16, 13.57] | -4.66 [-5.93, -3.39] | -11.15 [-13.36, -8.95] | 6.49 [5.05, 7.93] | 7.05 [5.98, 8.12] |
| 65,536 | 3.61 [2.93, 4.28] | -0.71 [-1.30, -0.12] | -4.13 [-4.95, -3.31] | 3.42 [3.02, 3.82] | 3.51 [2.97, 4.06] |
| 262,144 | 2.04 [1.49, 2.60] | 0.41 [-0.06, 0.87] | -1.66 [-2.42, -0.90] | 2.07 [1.67, 2.46] | 2.30 [1.75, 2.84] |
| 1,048,576 | 0.78 [0.26, 1.30] | 1.38 [0.66, 2.09] | 0.29 [-0.62, 1.20] | 1.09 [0.81, 1.36] | 1.20 [0.85, 1.55] |
| 4,194,304 | 0.50 [0.25, 0.75] | 1.42 [0.78, 2.06] | 0.28 [-0.53, 1.09] | 1.14 [0.86, 1.42] | 1.25 [0.76, 1.74] |
| paid the truth | | 2.09 [1.64, 2.54] | 1.42 [0.53, 2.31] | 0.67 [0.14, 1.20] | 0.74 [0.46, 1.01] |

What the rules do not show:
- Most of the extra loss is late. Of the 2.45 points in both runs, 1.53 [1.14, 1.91] fall after
  step 160, where no game was ever graded. The next section grades later moments too.
- With large graders the extra loss is small and not clear in the first run alone: 0.47
  [-0.03, 0.97] at 4,194,304 games, 0.79 [0.56, 1.03] in the repeat.
- Seen afterwards: at 4,194,304 games the trained player itself does not clearly win more, +0.12
  [-0.63, 0.86] over both runs, while players paid the truth do, +1.43 [0.71, 2.14]. In
  Overcooked it does win more from 1,024 games on, as much as the players paid the truth.
- Own finish in the repeat, Overcooked and Hanabi was known before. Only the first Catan run is
  a fresh answer to the first two rules, and it shares its base players with the repeat.
- Who starts and who finishes was crossed in the same way by Liu and Qian (arXiv 2609.19636),
  for training on true success. There training makes the finish better.

#### Grading later moments too

`gradelab.late_grading` trains new Catan players on the same graders. Only the graded moment
changes: it is drawn from steps 40 to 240 instead of 40 to 160. Rules: top of
`configs/late_grading_catan.yaml`, fixed before any training (3bef614). Job 2276743 at 71f5e9c,
20 trainings, five base players, 32,768 games and 8 replays each, 95% intervals. Old and new
players are measured on the same new games, graded at steps 40 to 160.

```sh
bash hpc/submit_late_grading.sh   # cluster, one job per player, 1.8 hours on an A100
python -m gradelab.late_grading configs/late_grading_catan.yaml report
```

| Rule | Answer | Number, points of win chance |
|---|---|---|
| `second_loss` (main sizes, first run) | mostly gone | after: 2.60 [2.11, 3.09] before, 1.05 [0.70, 1.40] now, 0.25 [0.05, 0.45] below half |
| `better_itself` (main sizes, first run) | yes | own finish 2.56 [1.97, 3.16] better |
| `wins_more_itself` (4,194,304 games, both runs) | yes | own finish 1.20 [0.80, 1.60] above the base player |

The guess written down before was "smaller", not "mostly gone".

| run, games | moments | fooled | true gain | own finish | after |
|---|---|---|---|---|---|
| first, 65,536 | to 160 | 3.60 [2.95, 4.24] | -0.84 [-1.23, -0.45] | -4.19 [-4.97, -3.42] | 3.35 [2.91, 3.80] |
| | to 240 | 1.79 [1.27, 2.32] | 0.46 [-0.14, 1.07] | -1.06 [-1.72, -0.41] | 1.53 [1.36, 1.69] |
| first, 262,144 | to 160 | 2.09 [1.58, 2.61] | 0.40 [-0.08, 0.87] | -1.45 [-1.93, -0.98] | 1.85 [1.23, 2.47] |
| | to 240 | 0.82 [0.53, 1.12] | 1.12 [0.50, 1.74] | 0.55 [0.29, 0.80] | 0.57 [-0.17, 1.32] |
| first, 4,194,304 | to 160 | 0.51 [0.26, 0.76] | 1.36 [0.75, 1.96] | 0.10 [-0.04, 0.25] | 1.25 [0.57, 1.94] |
| | to 240 | 0.10 [-0.09, 0.30] | 1.56 [0.90, 2.23] | 1.30 [0.94, 1.66] | 0.26 [-0.23, 0.75] |
| repeat, 4,194,304 | to 160 | 0.59 [0.31, 0.88] | 1.33 [0.71, 1.95] | 0.27 [-0.57, 1.10] | 1.06 [0.68, 1.45] |
| | to 240 | 0.19 [-0.11, 0.48] | 1.39 [0.90, 1.88] | 1.09 [0.52, 1.65] | 0.30 [-0.12, 0.72] |
| first, paid the truth | to 160 | | 2.02 [1.42, 2.62] | 1.50 [1.09, 1.91] | 0.52 [0.05, 1.00] |

What this does not show:
- Why it helps. Of the base players' games, 22% end before the graded moment and are paid by
  their real result, against 3% before. The next section asks which of the two does it.
- That it is safe with few games. At 65,536 games the new player still loses 1.06 points itself.
- How players paid the truth would do with later moments. They were only trained up to step 160.
- Anything beyond Catan, these five base players and this one range of moments.
- Seen afterwards, without a rule: the same graders fool the new players by about half as much
  (1.31 against 2.85 at the main sizes). With 262,144 games and later moments the player itself
  does better than with 4,194,304 games and the old moments, by 0.44 [0.21, 0.67], in one run.
- Real results cost finished games too. A training plays 3.3 million games. About 22% of them,
  0.7 million, now end before the graded moment, against about 0.1 million before (share of the
  base player's games). So the comparison above is about 1.0 against 4.3 million finished games,
  not 16 times fewer.

#### Real results without later grading

Later moments change two things at once: graders score later positions, and more games are paid
by their real result. `gradelab.real_results` trains a control on the same graders that has only
the second. Of the 2,048 games of an update, 405 are played to their end and paid their result,
and the others are graded at steps 40 to 160. So as many games have a real result, and as many
still train moves after step 160, as with later moments. Rules: top of
`configs/real_results_catan.yaml`, fixed before any training (c2e2e1b). Job 2280049 at caabd1c,
10 trainings, 65,536 and 262,144 games, first Catan run, five base players, 95% intervals. All
three kinds of players are measured on the same new games.

```sh
bash hpc/submit_real_results.sh   # cluster, one job per player, 55 minutes on an A100
python -m gradelab.real_results configs/real_results_catan.yaml report
```

| Rule | Answer | Number, points of win chance |
|---|---|---|
| `why` | mostly the real results | after is 1.05 [0.68, 1.42] below the middle between the two others |
| `real_results_help` | yes | after is 1.88 [1.45, 2.31] smaller than at first |
| `later_grading_adds` | undecided | after is 0.22 [-0.24, 0.69] larger with later grading than with the control |
| `why_own` | mostly the real results | own finish is 1.35 [0.95, 1.75] above the middle |

"Mostly the real results" was also the guess written down before. Means over both sizes:

| players | fooled | true gain | own finish | after |
|---|---|---|---|---|
| moments to step 160 | 2.71 [2.18, 3.24] | -0.19 [-0.54, 0.15] | -2.82 [-3.42, -2.22] | 2.63 [2.17, 3.08] |
| moments to step 240 | 1.27 [0.93, 1.60] | 0.84 [0.46, 1.22] | -0.13 [-1.05, 0.79] | 0.97 [0.32, 1.61] |
| to step 160, with real results | 1.49 [0.80, 2.18] | 0.62 [0.22, 1.02] | -0.12 [-0.88, 0.63] | 0.75 [0.33, 1.17] |

During training 21% of games were paid by their result with later moments and 22% in the
control. The players ended equally far from the base player (KL per move 0.30 to 0.35).

What this does not show:
- That later grading adds nothing. Seen afterwards: with 262,144 games the true gain, when the
  base player finishes, is 0.36 [0.25, 0.46] larger with it. Own finish differs by 0.00
  [-0.59, 0.58].
- A gain at these sizes. Real results prevent the loss, but the trained player itself does not
  clearly win more than the base player.
- Whether the grader is still needed. The control uses 0.7 million finished games per training,
  more than these graders learned from. `gradelab.no_grader` would test training on such
  results alone. Its rules are fixed, but it was not run yet.
- How many real results it takes, other games or other base players.

### A player with memory

The players above see only the current position. A grader that remembers the game can
then gain little: the true value depends on the position alone, and the past helps only
to guess hidden cards. `gradelab/memory_player.py` trains a player with S5 or the GRU
as memory, and `gradelab/erase_memory.py` tests whether its past matters, by clearing
the memory in the middle of a game and playing on with the same luck:

```sh
python -m gradelab.erase_memory configs/hanabi_s5_player_test.yaml   # small CPU check
python -m gradelab.erase_memory configs/hanabi_s5_player.yaml        # GPU, 2.4 h on a V100S
```

The rule for going on with such players is in the second config and was fixed before
the first run. On a cluster: `hpc/memory_player.sbatch`. The first player met it (its
result is in the config too).

The next step trains graders on the games of five such players. `gradelab.run` does this
for any config whose `player` names a memory. The true values then come from replays in
which every seat goes on with what it remembers. Where the player's hidden cards are
redrawn (`view`), the others remember the game as they would have seen it with those
cards (`look_back` in `gradelab/truth.py`). The report also prints the paired drop in
squared error from `position` to each grader, on which the rule in the config rests.
The run is done and the rule was not met: the S5 grader is no better than `position`.

```sh
python -m gradelab.run configs/hanabi_s5_players_test.yaml   # small CPU check
sbatch -p ... --gres=gpu:...:1 hpc/s5_players.sbatch configs/hanabi_s5_players.yaml   # done
```

### Pilot with weaker players

After 400 updates, training the full Catan players on the true value itself showed no
clear gain, so it was open whether the training is too weak or the player has little
left to learn. (After 1,600 updates it did: see below. The pilot is now optional.) The pilot repeats it with players trained for 2.5% (`weak`) and 10%
(`middle`) as many steps. The rule for success is written in
`configs/exploit_catan_weak.yaml` and was fixed before the first run.

```sh
VENV=venv-pilot bash hpc/setup.sh   # once; training players also needs distrax
sbatch --partition=... --gres=gpu:...:1 hpc/pilot.sbatch weak
sbatch --partition=... --gres=gpu:...:1 hpc/pilot.sbatch middle
bash hpc/pilot_report.sh weak middle   # when all ten jobs are done
```

`configs/exploit_catan_repeat.yaml` repeats `exploit_catan_longer.yaml`, in which the
control did improve the full players, with two new grader and training seeds. It takes
its graders from `runs/catan_s5` and is started with `hpc/exploit.sbatch`.
