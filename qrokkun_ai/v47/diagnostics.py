"""Training-only v46 H1 diagnostics; no learned model or student feature use."""
from types import SimpleNamespace
import torch
from qrokkun_ai.v46.model import PlayerV46, _unit_dirs
from qrokkun_env import constants as C

def h1_features(player, bullets, pad):
    unit = _unit_dirs().to(player)
    buffers = SimpleNamespace(_unit_dirs=unit, _vx=unit[:,0]*C.PLAYER_MAX_SPEED,
        _vy=unit[:,1]*C.PLAYER_MAX_SPEED,
        _steps_12=torch.arange(1,13,device=player.device,dtype=player.dtype),
        _act_eye=torch.eye(9,device=player.device,dtype=player.dtype))
    return PlayerV46.precompute_inputs(buffers,player,bullets,pad)[1]
