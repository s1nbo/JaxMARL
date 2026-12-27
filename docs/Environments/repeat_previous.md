# Repeat Previous

A JAX implementation of the Repeat Previous task from [POPGym: Benchmarking Partially Observable Reinforcement Learning](https://arxiv.org/abs/2303.01859). It has a single agent and is included to validate recurrent architectures. Each step shows the suit of one card, and the agent must name the suit shown `k` steps earlier.

The timing follows [Lu et al. (2023)](https://arxiv.org/abs/2303.03982), who ask for the card at step `t - k`. The original POPGym asks for step `t - k + 1` and ends one step earlier.

## Observation, action space and reward

The observation is a vector of length 9: the current suit (one-hot), the previous action (one-hot) and a flag for the first step. The 4 actions are the suits.

The reward is `1 / (52 * num_decks - k)` for a right answer, minus that for a wrong one, and 0 for the first `k` steps. A perfect episode returns 1 and random guessing returns -0.5 on average.

## Configurations

| Setting | Arguments | Episode length |
| --- | --- | --- |
| Easy (default) | `num_decks=1, k=4` | 52 |
| Medium | `num_decks=2, k=32` | 104 |
| Hard | `num_decks=3, k=64` | 156 |
