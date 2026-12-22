# Reading guide

Main paper: Lu et al., *Structured State Space Models for In-Context Reinforcement
Learning* (NeurIPS 2023), https://arxiv.org/abs/2303.03982

## Pass 1: the idea (about 1 hour)
Introduction, section 2.1, section 3.1, then the figures in section 4.

1. Why can a linear recurrence be computed in parallel, but a GRU cannot?
2. Why is a standard S4/S5 a problem when an episode ends mid-rollout?
3. What do the authors add to each scan element to fix it?

## Pass 2: the maths (2-3 hours)
Section 3.1 by hand, then Appendix A.

4. Why must the operator be associative?
5. For inputs u1, u2, u3 with a reset at step 2, what is the state after step 3?
   Compute it step by step, then with the operator grouped both ways.
6. Which state survives a reset exactly at step t: does u_t still count?

## Pass 3: the code (2-3 hours)
In popjaxrl's `algorithms/s5.py`, read `binary_operator_reset`, then `apply_ssm`,
then `SequenceLayer`. Compare with `ScannedRNN` in `baselines/MAPPO/mappo_rnn.py`.

7. Which line puts the previous hidden state into the scan?
8. What are the shapes of the S5 carry and the GRU carry?
9. Where in `mappo_rnn.py` would the S5 carry break?

## Pass 4: the experiments (1 hour)
Sections 4.1 and 4.2, Appendix B, then `run_popgym.py`.

10. Which settings in `run_popgym.py` differ from Appendix B?
11. Which result would convince Alex that a port is correct?

## Only if you get stuck
Smith et al., *Simplified State Space Layers for Sequence Modeling* (S5, ICLR 2023),
sections 2-3: https://openreview.net/forum?id=Ai8Hw3AXqks
HiPPO initialisation can stay a black box for now.

## My answers
