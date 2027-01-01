# Catan

Settlers of Catan (base game) for 2 to 4 players, written in JAX. Every player plays for themselves, cards are hidden, and games run for a few hundred actions.

```python
import jax
from jaxmarl import make

env = make("catan", num_agents=2, victory_points=10)
obs, state = env.reset(jax.random.key(0))
legal = env.get_legal_moves(state)          # {agent: bool[num_actions]}
actions = {a: legal[a].argmax() for a in env.agents}
obs, state, rewards, dones, info = env.step(jax.random.key(1), state, actions)
```

`info` holds `won`, `truncated` and `illegal`, each with one entry per agent.

One player acts per step: `env.current_player(state)`. This is not always the player whose turn it is, because a seven makes others discard. Everybody else has only the `noop` action.

## Settings

| Argument | Default | Meaning |
| --- | --- | --- |
| `num_agents` | `2` | Players (2-4); sizes every array |
| `victory_points` | `10` | Points needed to win (at least 3) |
| `show_bank_counts` | `False` | Show exact bank counts. With 2 players they give away the opponent's hand. If off, players see only whether each resource is available |
| `player_trading` | `False` | Adds a trade phase after the roll. **Offers are not implemented yet**, so the phase can only be left again |
| `number_placement` | `"spiral"` | `"spiral"` (official letter order from a random corner) or `"random"` |
| `random_first_player` | `True` | If `False`, `agent_0` always starts |
| `bank_shortage` | `"official"` | `"none"` pays nobody when the bank runs short, even if only one player is affected |
| `win_reward`, `loss_reward` | `1.0`, `0.0` | Paid to each player when somebody wins |
| `vp_reward` | `0.0` | Reward per public victory point gained |
| `max_steps` | `3000` | Cut-off without a winner (`info["truncated"]`) |
| `dice` | `"random"` | `"double"`: a roll pays twice or not at all, with equal chance. `"known"`: the rolls follow one order, the same in every game, and `roll_order` in the observation says where in it the game is |
| `open_cards` | `False` | Everybody sees all cards (`open_*` at the end of the observation) |
| `belief_particles` | `0` | Needed only for `resample_hidden` with 3-4 players, see below |

Rewards are per player and need not sum to zero, so there is no `"__all__"` reward.

## Actions

269 actions with 2 players, 288 with 3, 307 with 4. `env.action_id(kind, arg)`, `env.action_name(action)` and `env.action_slices` translate them.

| Kind | Number | Argument |
| --- | --- | --- |
| `roll`, `end_turn`, `buy_dev`, `play_knight`, `play_road_building` | 1 each | |
| `play_year_of_plenty` | 15 | pair of resources |
| `play_monopoly` | 5 | resource |
| `bank_trade` | 20 | give, get. Uses the best rate the player has (4:1, 3:1 or 2:1) |
| `discard` | 5 | resource, one card at a time |
| `move_robber` | 19 x players | tile, victim. 0 is nobody, `i` is the player `i` seats further on |
| `build_road` | 72 | edge |
| `build_settlement`, `build_city` | 54 each | node |
| `noop` | 1 | always last |

An illegal action changes nothing except the step count and sets `info["illegal"]`.

## Observations

A flat vector per agent (858 entries with 2 players, 1268 with 4). Seats are relative, "me, next player, ...", so one network can play every seat. `env.obs_slices` gives the position of each part by name.

The parts starting with `last_` describe the last public event: who did what, the dice, who was robbed and which cards everybody saw move. The sequence of observations therefore holds the full public history. A stolen card is shown only to thief and victim. Players see how many cards an opponent holds, not which ones; with 2 players and `show_bank_counts=False` an opponent's resources have to be remembered.

`env.get_full_obs(state)` returns the same vector followed by all hidden cards (`env.full_obs_slices`), e.g. for a centralised critic.

## Restarting from a position

`State` is a pytree that describes the game completely and holds no random key and no deck order. Dice, steals and card draws all come from the key given to `step`. To replay a position with new luck, step the same state with other keys.

- `env.step_env` does not reset. A finished game stays unchanged and gives zero reward.
- `env.play(key, state, action)` returns `(state, reward[players], illegal)` without observations. `env.play_with_chance` also takes the dice and draws.
- `env.resample_hidden(key, state, player)` returns `(state, ok)` with everything `player` cannot know redrawn. The player's own observation stays the same.
- `save_state(path, env, state)` and `load_state(path)` store one state or a batch.

With 2 players only the opponent's development cards are redrawn, because each player can work out the other's resources. With 3 or 4 players unseen steals hide resources too. The environment then tracks what each seat can know with `belief_particles` samples, which is approximate; `ok` is `False` if the samples of that player ran out. They make a step several times slower, so leave them off when training.

## Rules

Official base game rules, including: the longest road bonus stays with its holder on a tie and is lost if a settlement cuts the road; you can only win during your own turn; a development card cannot be played in the turn it was bought, and only one can be played per turn, also before rolling.

Two simplifications: players discard one after the other, starting with the one who rolled, and bank trades and building can be mixed freely after the roll.

`tests/catan/test_against_catanatron.py` plays the same games here and in [Catanatron](https://github.com/bcollazo/catanatron) and compares legal actions and states after every action. The differences we know of are listed there. `test_against_fastcatan.py` does the same with four players against [fastCatan](https://github.com/s1nbo/fastcatan).

## Training

```sh
python baselines/IPPO/ippo_ff_catan.py                    # settings for one 12 GB GPU
python baselines/IPPO/ippo_ff_catan.py NUM_ENVS=64 HIDDEN_SIZE=128 TOTAL_TIMESTEPS=5e5 EVAL_EVERY=15 EVAL_GAMES=128   # small CPU run
```

IPPO with a feed-forward network that all seats share. The log (`log.jsonl` in `SAVE_DIR`) shows the win rate against the two players below. A stopped run continues when started again with the same settings.

`observation_space(...).shape` is a tuple here. To run the recurrent `ippo_rnn_hanabi.py` on this game, use `.shape[0]` where it reads the shape.

## Players

`random_player` and `rule_player` (builds when it can, trades towards its next building, robs the leader) have the signature `player(env, key, state) -> action`.
