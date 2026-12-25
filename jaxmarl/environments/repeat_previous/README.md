# Repeat Previous

A single-agent memory task from [POPGym](https://arxiv.org/abs/2303.01859), included to validate recurrent architectures. Each step shows the suit of one card, and the agent must name the suit shown `k` steps earlier. It ends when the deck runs out.

| Difficulty | `num_decks` | `k` | Episode length |
|---|---|---|---|
| Easy | 1 | 4 | 52 |
| Medium | 2 | 32 | 104 |
| Hard | 3 | 64 | 156 |

```python
env = jaxmarl.make("repeat_previous", num_decks=3, k=64)
```

* **Observation**: current suit (one-hot), previous action (one-hot) and a first-step flag, 9 values in total.
* **Actions**: the 4 suits.
* **Reward**: `±1 / (num_cards - k)` for a right or wrong answer, and 0 for the first `k` steps. A perfect episode returns 1 and random guessing returns -0.5 on average.

The timing follows [Lu et al. (2023)](https://arxiv.org/abs/2303.03982), who ask for the card at step `t - k`. The original POPGym asks for step `t - k + 1` and ends one step earlier.
