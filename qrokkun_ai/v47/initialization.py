"""Historical untrained zero embedding, isolated from caller RNG."""
import torch
from qrokkun_ai.v35.initialization import random_player, locked_spawner
from qrokkun_ai.v21.agents.player_v21 import state_dict_sha256
from .model import PlayerV47

def random_player_v47(seed=17, *, hidden=472):
    if seed != 17 or hidden != 472:
        raise ValueError('Pv47 fixes historical seed17 hidden472')
    with torch.random.fork_rng(devices=[]):
        old = random_player(hidden)
        net = PlayerV47(hidden)
        net.load_state_dict(old.state_dict(), strict=True)
    return net

def actor_state_sha(net):
    return state_dict_sha256({k:v for k,v in net.state_dict().items() if k.startswith(('policy_body.', 'policy_head.'))})

def critic_state_sha(net):
    return state_dict_sha256({k:v for k,v in net.state_dict().items() if k.startswith(('value_body.', 'value_head.'))})
