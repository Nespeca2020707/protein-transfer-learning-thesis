import torch
import torch.nn as nn
from torch.nn import init
import torch.nn.functional as F
from plmfit.shared_utils.utils import get_activation_function
from plmfit.shared_utils.random_state import get_random_state

class LinearHead(nn.Module):

    def __init__(self, config):
        super(LinearHead, self).__init__()
        self.linear = nn.Linear(config['input_dim'], config['output_dim'])
        self.task = config['task']
        self.config = config
        if 'output_activation' in config:
            random_state = get_random_state()
            init.normal_(self.linear.weight, mean=0.0, std=0.01, generator=random_state)
            init.zeros_(self.linear.bias)
            self.activation = get_activation_function(config['output_activation'])

    def forward(self, x):
        if torch.backends.mps.is_available():
            x = x.to(torch.float)
        x = self.linear(x)
        if 'output_activation' in self.config:
            x = self.activation(x)
        return x

def init_head(config, input_dim):
    architecture = config['architecture_parameters'].copy()
    if architecture['network_type'] != 'linear':
        raise ValueError('The final protocol requires a linear head')
    architecture['input_dim'] = input_dim
    return LinearHead(architecture)
