# MAPPO Baseline

Pure JAX MAPPO implementation, based on the PureJaxRL PPO implementation.

## 🔎 Implementation Details
General features:
* Agents are controlled by a single network architecture (either FF or RNN).
* Parameters are shared between agents.
* `mappo_rnn.py` can use [S5](https://arxiv.org/abs/2303.03982) layers ([`jaxmarl/s5.py`](../../jaxmarl/s5.py)) instead of a GRU: add `+RNN_TYPE=s5` to the command. `S5_SSM_SIZE` (even, default `HIDDEN_SIZE`) sets the state size of a layer and `S5_N_LAYERS` (default 2) the number of layers.
* Each script has a `WorldStateWrapper` which provides a global `"world_state"` observation.

## 🚀 Usage

If you have cloned JaxMARL and are in the repository root, you can run the algorithms as scripts, e.g.
```
python baselines/MAPPO/mappo_rnn_smax.py
```
Each file has a distinct config file which resides within [`config`](https://github.com/FLAIROx/JaxMARL/tree/main/baselines/MAPPO/config).
The config file contains the MAPPO hyperparameters, the environment's parameters and the `wandb` details (`wandb` is disabled by default).
