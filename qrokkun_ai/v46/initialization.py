"""Deterministic isolated initialization for PlayerV46 and locked frozen Sv24 loader."""
from __future__ import annotations

import torch

from qrokkun_ai.v21.agents.player_v21 import state_dict_sha256
from qrokkun_ai.v35.initialization import locked_spawner

from .model import PlayerV46


def random_player_v46(
    seed: int = 17,
    *,
    hidden: int = 256,
    bullet_embed_dim: int = 64,
    attn_heads: int = 2,
    action_hidden: int = 128,
) -> PlayerV46:
    """Construct PlayerV46 inside an isolated RNG scope seeded deterministically."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed))
        return PlayerV46(
            hidden=hidden,
            bullet_embed_dim=bullet_embed_dim,
            attn_heads=attn_heads,
            action_hidden=action_hidden,
        )


def actor_state_dict(net: PlayerV46) -> dict[str, torch.Tensor]:
    return {
        k: v.detach().cpu()
        for k, v in net.state_dict().items()
        if k.startswith(("policy_b_enc_net.", "policy_global.", "policy_action_scorer."))
    }


def critic_state_dict(net: PlayerV46) -> dict[str, torch.Tensor]:
    return {
        k: v.detach().cpu()
        for k, v in net.state_dict().items()
        if k.startswith(("value_b_enc_net.", "value_body.", "value_head."))
    }


def actor_state_sha(net: PlayerV46) -> str:
    return state_dict_sha256(actor_state_dict(net))


def critic_state_sha(net: PlayerV46) -> str:
    return state_dict_sha256(critic_state_dict(net))


__all__ = [
    "random_player_v46",
    "locked_spawner",
    "actor_state_dict",
    "critic_state_dict",
    "actor_state_sha",
    "critic_state_sha",
]
