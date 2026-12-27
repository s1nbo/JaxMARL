# IPPO Baseline

Pure JAX IPPO implementation, based on the PureJaxRL PPO implementation.

## 🔎 Implementation Details
General features:
* Agents are controlled by a single network architecture (either FF or RNN).
* Parameters are shared between agents.
* `ippo_rnn.py` can use [S5](https://arxiv.org/abs/2303.03982) layers ([`jaxmarl/s5.py`](../../jaxmarl/s5.py)) instead of a GRU: add `+RNN_TYPE=s5` to the command. `S5_SSM_SIZE` (even, default `HIDDEN_SIZE`) sets the state size of a layer and `S5_N_LAYERS` (default 2) the number of layers.

## 🚀 Usage

If you have cloned JaxMARL and are in the repository root, you can run the algorithms as scripts, e.g.
```
python baselines/IPPO/ippo_rnn_smax.py
```
Each file has a distinct config file which resides within [`config`](https://github.com/FLAIROx/JaxMARL/tree/main/baselines/IPPO/config).
The config file contains the IPPO hyperparameters, the environment's parameters and for some config files the `wandb` details (`wandb` is disabled by default).
