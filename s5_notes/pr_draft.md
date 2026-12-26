<!-- DRAFT, not submitted. TODO marks what the 20-seed runs still have to fill in. -->
# Add S5 as an alternative to the GRU, with Repeat Previous to validate it

## Summary
This adds S5, a state space model, as an alternative to the GRU in `ippo_rnn.py` and
`mappo_rnn.py` (the "S5 RNN architecture" item on the roadmap). It also adds Repeat
Previous, a task from the original paper, to validate the implementation.

**S5**
- `jaxmarl/networks/s5.py`: S5 layers that handle episode resets, following
  [Lu et al. (2023)](https://arxiv.org/abs/2303.03982). They are called like `ScannedRNN`
  and reset in the same order: clear the state, then read the input. The layer is adapted
  from [lindermanlab/S5](https://github.com/lindermanlab/S5) (MIT, licence kept in the file).
- `RNN_TYPE: s5` selects it. The default is still `gru`.
- `ippo_rnn.py` takes optional layer sizes and an activation, to match the paper's network.
- The recurrent state was squeezed on all axes, which also dropped the batch axis when a
  minibatch held a single actor. It now only drops the leading axis.

**Repeat Previous**
- One card is shown per step, and the agent names the suit shown `k` steps earlier. It has
  a single agent. The timing follows Lu et al.; the original POPGym asks for `k - 1` steps.

**Checks**
- With the default configs, a short GRU run gives exactly the same trained parameters
  before and after this change in both scripts (Predator-Prey, CPU).
- With equal weights, the S5 layers match the authors' implementation
  ([popjaxrl](https://github.com/luchris429/popjaxrl)) in outputs, state and gradients, to
  a relative error below 1e-6.

## Results
Repeat Previous Hard, IPPO, settings of Table 3 in the paper, 15M steps. Best update of
each seed (the paper's score), mean ± std. Random play scores about -0.5, perfect play 1.

| | This PR (8 seeds, TODO 20) | Paper (8 seeds) |
|---|---|---|
| S5 | 0.998 ± 0.001 | 0.91 ± 0.01 |
| GRU | -0.479 ± 0.010 | -0.46 ± 0.01 |

S5 scores higher here than in the paper. The settings and the score match the paper's
description, and we have not found the reason. TODO: result of popjaxrl's own code at the
same size.

20 seeds each, best update, mean and 95% bootstrap interval:

| Environment | Algorithm | S5 | GRU |
|---|---|---|---|
| Repeat Previous Hard | IPPO | TODO | TODO |
| Repeat Previous Hard | MAPPO | TODO | TODO |
| Predator-Prey (grid) | IPPO | TODO | TODO |
| Predator-Prey (grid) | MAPPO | TODO | TODO |
| Traffic Junction (medium) | IPPO | TODO | TODO |
| Traffic Junction (medium) | MAPPO | TODO | TODO |

The settings were not tuned for S5. The networks are not the same size: the S5 memory has
1.05M parameters and the GRU 0.39M in the IPPO Repeat Previous config, and 132k against
99k in the grid configs.

## Checklist
- [x] Tests added or updated
- [x] Docs updated (docstrings, README, or tutorial as appropriate)
- [x] Linting passes (`ruff check .`)
- [ ] For new environments: IPPO results on 20 seeds included

🤖 Generated with [Claude Code](https://claude.com/claude-code)
