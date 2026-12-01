"""Strict local Pv37 BEST u160 loading for warm-start actor and frozen KL reference."""
from dataclasses import dataclass
from pathlib import Path
import shutil
import torch

from qrokkun_ai.v21.agents.player_v21 import state_dict_sha256
from qrokkun_ai.v24.core import file_hash
from qrokkun_ai.v31.core import finite
from qrokkun_ai.v35.initialization import random_player
from qrokkun_ai.v35.model import PlayerV35
from qrokkun_ai.v40.protocol import OLD_DIGEST
from .roles import arm_contract

ACTOR_PREFIXES = ("policy_body.", "policy_head.")
CRITIC_PREFIXES = ("value_body.", "value_head.")


@dataclass
class ReferencePolicy:
    model: PlayerV35
    local: Path
    identity: dict


def actor_state_dict(model: PlayerV35) -> dict[str, torch.Tensor]:
    return {k: v for k, v in model.state_dict().items() if k.startswith(ACTOR_PREFIXES)}


def critic_state_dict(model: PlayerV35) -> dict[str, torch.Tensor]:
    return {k: v for k, v in model.state_dict().items() if k.startswith(CRITIC_PREFIXES)}


def actor_state_sha(model: PlayerV35) -> str:
    return state_dict_sha256(actor_state_dict(model))


def critic_state_sha(model: PlayerV35) -> str:
    return state_dict_sha256(critic_state_dict(model))


def validate_identity(identity: dict) -> None:
    expected = arm_contract("Pv45")["reference_policy"]
    if identity != expected:
        raise ValueError("reference policy artifact identity mismatch")


def verify_input(path) -> dict:
    expected = arm_contract("Pv45")["reference_policy"]
    if file_hash(path) != expected["file_sha"]:
        raise ValueError("reference checkpoint file SHA mismatch")
    return expected


def validate_payload(payload: dict, *, hidden: int = 472) -> PlayerV35:
    expected = arm_contract("Pv45")["reference_policy"]
    if (
        payload["schema"] != "pv37_checkpoint_v2"
        or payload["arm"] != "Pv37m"
        or payload["environment"] != "Gv36"
        or payload["update"] != 160
        or payload["completed_updates"] != 160
        or payload["source_tree_sha"] != OLD_DIGEST
    ):
        raise ValueError("reference checkpoint metadata mismatch")
    with torch.random.fork_rng(devices=[]):
        model = PlayerV35.from_metadata(payload["architecture"])
    if model.hidden != hidden:
        raise ValueError("reference checkpoint hidden mismatch")
    model.load_state_dict(payload["model"], strict=True)
    finite(model.state_dict())
    if state_dict_sha256(model.state_dict()) != expected["state_sha"]:
        raise ValueError("reference checkpoint full state SHA mismatch")
    if actor_state_sha(model) != expected["actor_state_sha"]:
        raise ValueError("reference checkpoint actor state SHA mismatch")
    model.requires_grad_(False)
    model.eval()
    return model


def load_reference_policy(path, scratch) -> ReferencePolicy:
    expected = verify_input(path)
    local = Path(scratch) / ("pv45-ref-" + expected["file_sha"] + ".pt")
    if not local.exists():
        shutil.copyfile(path, local)
    verify_input(local)
    with torch.random.fork_rng(devices=[]):
        model = validate_payload(torch.load(local, map_location="cpu", weights_only=False))
    return ReferencePolicy(model=model, local=local, identity=expected)


def build_warmstart_student(ref_policy: ReferencePolicy) -> PlayerV35:
    """Create PlayerV35 with Pv37 BEST actor weights and fresh seed-17 random critic weights."""
    contract = arm_contract("Pv45")
    with torch.random.fork_rng(devices=[]):
        student = random_player(hidden=ref_policy.model.hidden)
    ref_sd = ref_policy.model.state_dict()
    student_sd = student.state_dict()
    merged = {}
    for k, v in student_sd.items():
        if k.startswith(ACTOR_PREFIXES):
            merged[k] = ref_sd[k].detach().cpu().clone()
        elif k.startswith(CRITIC_PREFIXES):
            merged[k] = v.detach().cpu().clone()
        else:
            raise ValueError(f"unexpected parameter key in PlayerV35: {k}")
    student.load_state_dict(merged, strict=True)
    finite(student.state_dict())
    if actor_state_sha(student) != contract["initial_actor_state_sha"]:
        raise ValueError("warm-start initial actor state SHA mismatch")
    if critic_state_sha(student) != contract["initial_critic_state_sha"]:
        raise ValueError("warm-start initial critic state SHA mismatch")
    if state_dict_sha256(student.state_dict()) != contract["initial_player_state_sha"]:
        raise ValueError("warm-start initial player state SHA mismatch")
    return student


def verify_reference_policy(ref_policy: ReferencePolicy) -> None:
    validate_identity(ref_policy.identity)
    verify_input(ref_policy.local)
    finite(ref_policy.model.state_dict())
    if (
        ref_policy.model.training
        or any(p.requires_grad or p.grad is not None for p in ref_policy.model.parameters())
        or state_dict_sha256(ref_policy.model.state_dict()) != ref_policy.identity["state_sha"]
    ):
        raise ValueError("frozen reference policy mutated")
