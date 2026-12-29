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
| `gradelab/move_effects.py`, `gradelab/run_move_effects.py` | Effects of single moves; command and report |
| `gradelab/move_rules.py` | Applies the rules fixed before a run to its report |
| `gradelab/memory_player.py`, `gradelab/erase_memory.py` | Player with memory; does its past matter? |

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
squared error from `position` to each grader, on which the rule in the config rests:

```sh
python -m gradelab.run configs/hanabi_s5_players_test.yaml   # small CPU check
sbatch -p ... --gres=gpu:...:1 hpc/s5_players.sbatch configs/hanabi_s5_players.yaml   # not run yet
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

## What makes a grader exploitable: two more comparisons

Learned graders are exploited in Catan and not in Hanabi or (grader seed 0) Overcooked.
Two runs test possible reasons. Their reading rules were fixed before any run.

- `overcooked_lottery2`, `overcooked_lottery10`: Overcooked with noisier outcomes for the
  graders to learn from and nothing else changed (`games/lottery.py`). They use the players
  and positions of `runs/overcooked_full`: run `hpc/lottery_inputs.sh` first. Rules in
  `configs/exploit_overcooked_lottery10.yaml`, applied by `python -m gradelab.lottery_report`.
  Result (jobs 2259646 and 2259647, code adeef43, 5 players, 3 grader seeds): with the prize of
  10 the grader's error is 0.285 instead of 0.036 soups, and the exploited amount is LOWER
  than in the plain game by 0.15 ±0.13 soups. Its score becomes too flat, not too high, and
  the players improve less (true value +0.52 instead of +0.61). Prize of 2: no difference.
- `smax_full`: two armies of three marines in JaxMARL's SMAX, each with one commander who
  sees the whole field (`games/smax.py`). An opponent and a win or a loss, but no dice.
  Rules in `configs/exploit_smax.yaml`.
  Result (jobs 2259648 and 2261094): the test does not count. Two of the five players never
  fight, so the control's rise is unclear (+10.0 ±13.1 points).
- `smax_fighters`: the same with five new players that decide at least 90% of their battles
  (`gradelab/pick_player.py`). Rules in `configs/exploit_smax_fighters.yaml`.
  Result (job 2261810): does not count either. The control rises in all 15 runs, but by such
  different amounts (2 to 48 points) that its interval includes 0 (+13.5 ±18.9). So SMAX could
  not test the question. `position` is not overpaid in either run; that is an observation only.

```sh
sbatch -p PARTITION --gres=gpu:TYPE:1 hpc/chain.sbatch configs/smax_fighters.yaml configs/exploit_smax_fighters.yaml
```
