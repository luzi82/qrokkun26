"""Strict local Pv37 BEST loading; only the frozen policy is evaluated."""
from dataclasses import dataclass
from pathlib import Path
import shutil
import torch
from qrokkun_ai.v24.core import file_hash
from qrokkun_ai.v21.agents.player_v21 import state_dict_sha256
from qrokkun_ai.v35.model import PlayerV35
from qrokkun_ai.v31.core import finite
from .roles import arm_contract
from qrokkun_ai.v40.protocol import OLD_DIGEST

@dataclass
class Teacher:
    model: PlayerV35
    local: Path
    identity: dict

def validate_identity(identity):
    expected=arm_contract('Pv42')['teacher']
    if identity!=expected: raise ValueError('teacher artifact identity')

def verify_input(path):
    expected=arm_contract('Pv42')['teacher']
    if file_hash(path)!=expected['file_sha']: raise ValueError('teacher file SHA')
    return expected

def validate_payload(payload, *, hidden=472):
    expected=arm_contract('Pv42')['teacher']
    if (payload['schema']!='pv37_checkpoint_v2' or payload['arm']!='Pv37m'
        or payload['environment']!='Gv36' or payload['update']!=160
        or payload['completed_updates']!=160
        or payload['source_tree_sha']!=OLD_DIGEST): raise ValueError('teacher checkpoint metadata')
    with torch.random.fork_rng(devices=[]):
        model=PlayerV35.from_metadata(payload['architecture'])
    if model.hidden!=hidden: raise ValueError('teacher hidden')
    model.load_state_dict(payload['model'],strict=True)
    finite(model.state_dict())
    if state_dict_sha256(model.state_dict())!=expected['state_sha']: raise ValueError('teacher full state SHA')
    model.requires_grad_(False); model.eval()
    return model

def load_teacher(path, scratch):
    expected=verify_input(path)
    local=Path(scratch)/('pv42-teacher-'+expected['file_sha']+'.pt')
    if not local.exists(): shutil.copyfile(path,local)
    verify_input(local)
    with torch.random.fork_rng(devices=[]):
        model=validate_payload(torch.load(local,map_location='cpu',weights_only=False))
    return Teacher(model,local,expected)

def verify_teacher(teacher):
    validate_identity(teacher.identity)
    verify_input(teacher.local)
    finite(teacher.model.state_dict())
    if (teacher.model.training or any(p.requires_grad or p.grad is not None for p in teacher.model.parameters())
        or state_dict_sha256(teacher.model.state_dict())!=teacher.identity['state_sha']):
        raise ValueError('frozen teacher changed')
