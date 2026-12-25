"""Sinan's S5 (jaxmarl/networks/s5.py) in the memory slot of the graders.

StackedS5 must be told its state size and number of layers, but the slot calls
modules without arguments. This class only fills those in. It is not in
gradelab/models/ because nothing there may depend on JaxMARL.
"""

import flax.linen as nn

from jaxmarl.networks.s5 import StackedS5

# With two layers and a state as large as the features, S5 has about 1.3 times
# the parameters of the GRU at 256 features. Four layers would have 2.7 times.
LAYERS = 2


class S5(nn.Module):
    @nn.compact
    def __call__(self, carry, x):
        return StackedS5(x[0].shape[-1], LAYERS)(carry, x)

    @staticmethod
    def initialize_carry(batch, features):
        return StackedS5.initialize_carry(batch, features, LAYERS)
