"""PlayerV46 — Permutation-Invariant Bullet Set/Attention + Multi-Horizon Shared Action Scorer (Pure NN)."""
from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

from qrokkun_env import constants as C
from qrokkun_env.env import ACTIONS, ACTION_TO_DIR

ARCHITECTURE = "player_v46_set_attn_multihorizon_decoupled"
ARCHITECTURE_VERSION = 1
MAX_BULLETS = 64
PLAYER_FEAT = 6
OBS_BULLET_FEAT = 4
BULLET_TOKEN_DIM = 8
ACTION_FEAT_DIM = 11
HORIZONS = (1, 3, 6, 12)
BULLET_RADIUS_EST = 2.6
HIT_RADIUS = C.PLAYER_RADIUS + BULLET_RADIUS_EST
HALF_W = C.FIELD_W * 0.5
HALF_H = C.FIELD_H * 0.5
CX = C.FIELD_X + HALF_W
CY = C.FIELD_Y + HALF_H
X_MIN = C.FIELD_X + C.PLAYER_MARGIN
X_MAX = C.FIELD_X + C.FIELD_W - C.PLAYER_MARGIN
Y_MIN = C.FIELD_Y + C.PLAYER_MARGIN
Y_MAX = C.FIELD_Y + C.FIELD_H - C.PLAYER_MARGIN


def _unit_dirs() -> torch.Tensor:
    dirs = []
    for a in ACTIONS:
        dx, dy = ACTION_TO_DIR[a]
        if dx != 0.0 or dy != 0.0:
            norm = math.hypot(dx, dy)
            dx, dy = dx / norm, dy / norm
        dirs.append((dx, dy))
    return torch.tensor(dirs, dtype=torch.float32)


class BulletSetEncoder(nn.Module):
    """Permutation-invariant masked max + multi-head attention pooling over up to 64 live bullets."""

    def __init__(self, in_dim: int = BULLET_TOKEN_DIM, embed_dim: int = 64, attn_heads: int = 2) -> None:
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.attn_heads = int(attn_heads)
        self.out_dim = self.embed_dim * (1 + self.attn_heads)
        self.b_enc = nn.Sequential(
            nn.Linear(in_dim, self.embed_dim),
            nn.SiLU(),
            nn.Linear(self.embed_dim, self.embed_dim),
            nn.SiLU(),
        )
        self.b_attn = nn.Linear(self.embed_dim, self.attn_heads)

    def forward(self, b_tok: torch.Tensor, pad: torch.Tensor) -> torch.Tensor:
        """Encode bullet tokens [N, K, 8] with pad [N, K] (True=empty) -> [N, embed_dim*(1+heads)]."""
        n = int(b_tok.shape[0])
        live = ~pad
        # Fast exact compaction for single-sample CPU rollouts.
        if n == 1:
            idx = live[0].nonzero(as_tuple=False).squeeze(-1)
            if idx.numel() == 0:
                return torch.zeros((1, self.out_dim), device=b_tok.device, dtype=b_tok.dtype)
            bh = self.b_enc(b_tok[:, idx, :])  # [1, M, D]
            b_max = bh.max(dim=1).values  # [1, D]
            w = F.softmax(self.b_attn(bh), dim=1)  # [1, M, H]
            b_att = torch.einsum("nmh,nmd->nhd", w, bh).reshape(1, -1)
            return torch.cat((b_max, b_att), dim=-1)

        bh = self.b_enc(b_tok)  # [N, K, D]
        mask = live.unsqueeze(-1)  # [N, K, 1]
        has_any = live.any(dim=1, keepdim=True)  # [N, 1]
        neg_big = torch.full_like(bh, -1e9)
        b_max = torch.where(mask, bh, neg_big).max(dim=1).values
        b_max = torch.where(has_any, b_max, torch.zeros_like(b_max))

        att_raw = self.b_attn(bh)  # [N, K, H]
        att_logits = torch.where(mask, att_raw, torch.full_like(att_raw, -1e9))
        w = torch.where(
            has_any.unsqueeze(-1),
            F.softmax(att_logits, dim=1),
            torch.zeros_like(att_logits),
        )
        b_att = torch.einsum("nkh,nkd->nhd", w, bh).reshape(n, -1)
        return torch.cat((b_max, b_att), dim=-1)


class PlayerV46(nn.Module):
    """Fully decoupled Actor-Critic pure NN with permutation-invariant bullet attention & multi-horizon action scoring."""

    architecture = ARCHITECTURE
    architecture_version = ARCHITECTURE_VERSION

    def __init__(
        self,
        hidden: int = 256,
        bullet_embed_dim: int = 64,
        attn_heads: int = 2,
        action_hidden: int = 128,
    ) -> None:
        super().__init__()
        if isinstance(hidden, bool) or not isinstance(hidden, int) or hidden <= 0:
            raise ValueError(f"invalid hidden: {hidden!r}")
        if isinstance(bullet_embed_dim, bool) or not isinstance(bullet_embed_dim, int) or bullet_embed_dim <= 0:
            raise ValueError(f"invalid bullet_embed_dim: {bullet_embed_dim!r}")
        if isinstance(attn_heads, bool) or not isinstance(attn_heads, int) or attn_heads <= 0:
            raise ValueError(f"invalid attn_heads: {attn_heads!r}")
        if isinstance(action_hidden, bool) or not isinstance(action_hidden, int) or action_hidden <= 0:
            raise ValueError(f"invalid action_hidden: {action_hidden!r}")

        self.hidden = int(hidden)
        self.bullet_embed_dim = int(bullet_embed_dim)
        self.attn_heads = int(attn_heads)
        self.action_hidden = int(action_hidden)
        self.max_bullets = MAX_BULLETS
        self.horizons = list(HORIZONS)

        pool_dim = self.bullet_embed_dim * (1 + self.attn_heads)
        self.global_in_dim = PLAYER_FEAT + pool_dim + len(ACTIONS) * ACTION_FEAT_DIM  # 6 + 192 + 99 = 297

        # Decoupled Actor branch
        self.policy_b_enc_net = BulletSetEncoder(BULLET_TOKEN_DIM, self.bullet_embed_dim, self.attn_heads)
        self.policy_global = nn.Sequential(
            nn.Linear(self.global_in_dim, self.hidden),
            nn.SiLU(),
            nn.Linear(self.hidden, self.hidden),
            nn.SiLU(),
        )
        self.policy_action_scorer = nn.Sequential(
            nn.Linear(self.hidden + ACTION_FEAT_DIM + len(ACTIONS), self.action_hidden),
            nn.SiLU(),
            nn.Linear(self.action_hidden, 1),
        )

        # Decoupled Critic branch (zero shared parameters with Actor)
        self.value_b_enc_net = BulletSetEncoder(BULLET_TOKEN_DIM, self.bullet_embed_dim, self.attn_heads)
        self.value_body = nn.Sequential(
            nn.Linear(self.global_in_dim, self.hidden),
            nn.SiLU(),
            nn.Linear(self.hidden, self.hidden),
            nn.SiLU(),
        )
        self.value_head = nn.Linear(self.hidden, 1)

        # Non-persistent geometric constants (excluded from state_dict so state_sha covers learned weights cleanly)
        unit = _unit_dirs()
        self.register_buffer("_unit_dirs", unit, persistent=False)
        self.register_buffer("_vx", unit[:, 0] * C.PLAYER_MAX_SPEED, persistent=False)
        self.register_buffer("_vy", unit[:, 1] * C.PLAYER_MAX_SPEED, persistent=False)
        self.register_buffer("_act_eye", torch.eye(len(ACTIONS), dtype=torch.float32), persistent=False)
        self.register_buffer("_steps_12", torch.arange(1, 13, dtype=torch.float32), persistent=False)

    def actor_parameters(self) -> list[nn.Parameter]:
        return (
            list(self.policy_b_enc_net.parameters())
            + list(self.policy_global.parameters())
            + list(self.policy_action_scorer.parameters())
        )

    def critic_parameters(self) -> list[nn.Parameter]:
        return (
            list(self.value_b_enc_net.parameters())
            + list(self.value_body.parameters())
            + list(self.value_head.parameters())
        )

    def architecture_metadata(self) -> dict[str, Any]:
        return {
            "architecture": self.architecture,
            "architecture_version": self.architecture_version,
            "actions": list(ACTIONS),
            "n_actions": len(ACTIONS),
            "player_feat": PLAYER_FEAT,
            "obs_bullet_feat": OBS_BULLET_FEAT,
            "bullet_token_dim": BULLET_TOKEN_DIM,
            "action_feat_dim": ACTION_FEAT_DIM,
            "max_bullets": self.max_bullets,
            "horizons": list(self.horizons),
            "bullet_embed_dim": self.bullet_embed_dim,
            "attn_heads": self.attn_heads,
            "hidden": self.hidden,
            "action_hidden": self.action_hidden,
            "param_count": sum(p.numel() for p in self.parameters() if p.requires_grad),
        }

    @classmethod
    def from_metadata(cls, metadata: dict[str, Any]) -> PlayerV46:
        if not isinstance(metadata, dict):
            raise ValueError("v46 architecture metadata dict required")
        if metadata.get("architecture") != ARCHITECTURE:
            raise ValueError(f"unsupported architecture: {metadata.get('architecture')!r}")
        ver = metadata.get("architecture_version")
        if type(ver) is not int or ver != ARCHITECTURE_VERSION:
            raise ValueError(f"unsupported architecture_version: {ver!r}")
        for key in ("hidden", "bullet_embed_dim", "attn_heads", "action_hidden"):
            val = metadata.get(key)
            if type(val) is not int or val <= 0:
                raise ValueError(f"invalid v46 metadata field {key}: {val!r}")
        net = cls(
            hidden=metadata["hidden"],
            bullet_embed_dim=metadata["bullet_embed_dim"],
            attn_heads=metadata["attn_heads"],
            action_hidden=metadata["action_hidden"],
        )
        if metadata != net.architecture_metadata():
            raise ValueError("v46 architecture metadata mismatch")
        return net

    @torch.no_grad()
    def precompute_inputs(
        self, player: torch.Tensor, bullets: torch.Tensor, pad: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Parameter-free deterministic 8D bullet tokens [N, 64, 8] and 11D multi-horizon action features [N, 9, 11]."""
        n = int(player.shape[0])
        device = player.device
        dtype = player.dtype
        live = ~pad[:, :MAX_BULLETS]  # [N, 64]
        b = bullets[:, :MAX_BULLETS, :]  # [N, 64, 4]

        # 1. 8D physics bullet tokens (exact 0 on padded slots)
        rx = b[:, :, 0] * C.FIELD_W
        ry = b[:, :, 1] * C.FIELD_H
        vx = b[:, :, 2] * 200.0
        vy = b[:, :, 3] * 200.0
        dist = torch.hypot(rx, ry)
        dot_rv = rx * vx + ry * vy
        closing = -dot_rv / (dist * 200.0 + 1e-6)
        v2 = vx * vx + vy * vy + 1e-2
        t_cpa = torch.clamp(-dot_rv / v2, 0.0, 0.5)
        d_cpa = torch.hypot(rx + vx * t_cpa, ry + vy * t_cpa)
        b_tok = torch.stack(
            (
                b[:, :, 0],
                b[:, :, 1],
                b[:, :, 2],
                b[:, :, 3],
                torch.clamp(dist / 200.0, 0.0, 2.0),
                torch.clamp(closing, -2.0, 2.0),
                t_cpa * 2.0,
                torch.clamp(d_cpa / 100.0, 0.0, 2.0),
            ),
            dim=-1,
        )
        b_tok = b_tok * live.unsqueeze(-1).to(dtype)

        # 2. Vectorized 12-step discrete zero-inertia kinematic forecast over all live bullets
        px0 = player[:, 0] * HALF_W + CX  # [N]
        py0 = player[:, 1] * HALF_H + CY
        steps = self._steps_12  # [12]
        # Player clamped positions at t=1..12: [N, 12, 9]
        # Note: since constant action direction never reverses sign, clamping per-step == clamping px0 + t*v*DT!
        px_t = torch.clamp(
            px0[:, None, None] + steps[None, :, None] * (self._vx[None, None, :] * C.DT),
            X_MIN,
            X_MAX,
        )
        py_t = torch.clamp(
            py0[:, None, None] + steps[None, :, None] * (self._vy[None, None, :] * C.DT),
            Y_MIN,
            Y_MAX,
        )

        # Compact live bullets for N == 1 fast CPU path
        if n == 1:
            idx = live[0].nonzero(as_tuple=False).squeeze(-1)
            k = int(idx.numel())
            if k > 0:
                b_use = b[:, idx, :]
                live_use = None
            else:
                b_use = None
                live_use = None
        else:
            k = MAX_BULLETS
            b_use = b
            live_use = live

        if k == 0 or b_use is None:
            step_min = torch.full((n, 12, len(ACTIONS)), 999.0, device=device, dtype=dtype)
        else:
            bx0 = b_use[:, :, 0] * C.FIELD_W + px0.unsqueeze(1)  # [N, K]
            by0 = b_use[:, :, 1] * C.FIELD_H + py0.unsqueeze(1)
            bvx = b_use[:, :, 2] * 200.0
            bvy = b_use[:, :, 3] * 200.0
            bx_t = bx0[:, None, :] + steps[None, :, None] * (bvx[:, None, :] * C.DT)  # [N, 12, K]
            by_t = by0[:, None, :] + steps[None, :, None] * (bvy[:, None, :] * C.DT)
            # Pairwise distance [N, 12, 9, K]
            dx = bx_t.unsqueeze(2) - px_t.unsqueeze(3)
            dy = by_t.unsqueeze(2) - py_t.unsqueeze(3)
            d = torch.hypot(dx, dy) - HIT_RADIUS
            if live_use is not None:
                d = torch.where(live_use[:, None, None, :], d, torch.full_like(d, 999.0))
            step_min = d.min(dim=3).values  # [N, 12, 9]

        cum_min = torch.cummin(step_min, dim=1).values  # [N, 12, 9]
        c1 = cum_min[:, 0, :]
        c3 = cum_min[:, 2, :]
        c6 = cum_min[:, 5, :]
        c12 = cum_min[:, 11, :]

        # First collision frame index (0..11) or 12 if safe all 12 frames
        collided = step_min <= 0.0  # [N, 12, 9]
        any_col = collided.any(dim=1)  # [N, 9]
        first_col_idx = collided.to(torch.int64).argmax(dim=1).to(dtype)  # [N, 9] in 0..11
        ttc = torch.where(any_col, first_col_idx, torch.full_like(first_col_idx, 12.0))

        center_dot = -(player[:, 0:1] * self._unit_dirs[:, 0].unsqueeze(0) + player[:, 1:2] * self._unit_dirs[:, 1].unsqueeze(0))
        px6 = px_t[:, 5, :]
        py6 = py_t[:, 5, :]
        wall_dist_6 = torch.minimum(
            torch.minimum(px6 - X_MIN, X_MAX - px6),
            torch.minimum(py6 - Y_MIN, Y_MAX - py6),
        ) / 100.0

        act_feat = torch.stack(
            (
                torch.clamp(c1, -10.0, 30.0) / 15.0,
                torch.clamp(c3, -10.0, 30.0) / 15.0,
                torch.clamp(c6, -10.0, 30.0) / 15.0,
                torch.clamp(c12, -10.0, 30.0) / 15.0,
                (c1 > 0.0).to(dtype),
                (c3 > 0.0).to(dtype),
                (c6 >= 1.0).to(dtype),
                (c12 >= 2.0).to(dtype),
                ttc / 12.0,
                center_dot,
                wall_dist_6,
            ),
            dim=-1,
        )  # [N, 9, 11]
        return b_tok, act_feat

    def _policy_logits_from_precomputed(
        self, player: torch.Tensor, b_tok: torch.Tensor, pad: torch.Tensor, act_feat: torch.Tensor
    ) -> torch.Tensor:
        n = int(player.shape[0])
        b_pool = self.policy_b_enc_net(b_tok, pad[:, :MAX_BULLETS])  # [N, 192]
        g_in = torch.cat((player, b_pool, act_feat.reshape(n, -1)), dim=-1)  # [N, 297]
        g_ctx = self.policy_global(g_in)  # [N, hidden]
        g_exp = g_ctx.unsqueeze(1).expand(n, len(ACTIONS), self.hidden)
        eye = self._act_eye.unsqueeze(0).expand(n, -1, -1)
        a_in = torch.cat((g_exp, act_feat, eye), dim=-1)  # [N, 9, hidden+20]
        return self.policy_action_scorer(a_in).squeeze(-1)  # [N, 9]

    def _value_from_precomputed(
        self, player: torch.Tensor, b_tok: torch.Tensor, pad: torch.Tensor, act_feat: torch.Tensor
    ) -> torch.Tensor:
        n = int(player.shape[0])
        b_pool = self.value_b_enc_net(b_tok, pad[:, :MAX_BULLETS])  # [N, 192]
        v_in = torch.cat((player, b_pool, act_feat.reshape(n, -1)), dim=-1)  # [N, 297]
        return self.value_head(self.value_body(v_in)).squeeze(-1)  # [N]

    def forward_from_precomputed(
        self, player: torch.Tensor, b_tok: torch.Tensor, pad: torch.Tensor, act_feat: torch.Tensor
    ) -> tuple[Categorical, torch.Tensor]:
        logits = self._policy_logits_from_precomputed(player, b_tok, pad, act_feat)
        values = self._value_from_precomputed(player, b_tok, pad, act_feat)
        return Categorical(logits=logits), values

    def forward_policy(
        self, player: torch.Tensor, bullets: torch.Tensor, pad: torch.Tensor
    ) -> Categorical:
        b_tok, act_feat = self.precompute_inputs(player, bullets, pad)
        return Categorical(logits=self._policy_logits_from_precomputed(player, b_tok, pad, act_feat))

    def forward_value(
        self, player: torch.Tensor, bullets: torch.Tensor, pad: torch.Tensor
    ) -> torch.Tensor:
        b_tok, act_feat = self.precompute_inputs(player, bullets, pad)
        return self._value_from_precomputed(player, b_tok, pad, act_feat)

    def forward(
        self, player: torch.Tensor, bullets: torch.Tensor, pad: torch.Tensor
    ) -> tuple[Categorical, torch.Tensor]:
        b_tok, act_feat = self.precompute_inputs(player, bullets, pad)
        return self.forward_from_precomputed(player, b_tok, pad, act_feat)
