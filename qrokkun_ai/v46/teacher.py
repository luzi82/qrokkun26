"""Batched pure-observation hierarchical H12 + 2-stage turn-escape teacher (Pv46)."""
from __future__ import annotations

import torch

from qrokkun_env import constants as C
from qrokkun_env.env import ACTIONS

from .model import (
    CX,
    CY,
    HALF_H,
    HALF_W,
    HIT_RADIUS,
    MAX_BULLETS,
    X_MAX,
    X_MIN,
    Y_MAX,
    Y_MIN,
    _unit_dirs,
)

D1 = 3
D2 = 15
H12_MARGIN = 2.0
SOFT_TEMP = 25.0


@torch.no_grad()
def compute_teacher_v46(
    player: torch.Tensor,
    bullets: torch.Tensor,
    pad: torch.Tensor,
    *,
    d1: int = D1,
    d2: int = D2,
    h12_margin: float = H12_MARGIN,
    soft_temp: float = SOFT_TEMP,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute (hard_targets [N] long, soft_logits [N, 9] float32, is_critical [N] bool).

    Uses v21-style observation-space float32 kinematics across all 64 live bullets (bullet_r = 2.6).
    Normal rows (any action has min_c12 >= h12_margin) use smooth H12 corridor + center-pull.
    Critical rows (~any safe12) evaluate all 81 two-stage (a1 for d1 -> a2 for d2) turn trajectories
    with absorbing stage-1 death handoff, H1>0 dominance, and calibrated soft_logits (4 log-odds/frame).
    """
    n = int(player.shape[0])
    device = player.device
    n_act = len(ACTIONS)

    unit = _unit_dirs().to(device=device, dtype=torch.float32)  # [9, 2]
    vx = unit[:, 0] * C.PLAYER_MAX_SPEED  # [9]
    vy = unit[:, 1] * C.PLAYER_MAX_SPEED  # [9]

    p = player.to(torch.float32)
    b = bullets[:, :MAX_BULLETS, :].to(torch.float32)
    live = ~pad[:, :MAX_BULLETS]  # [N, 64]

    px0 = p[:, 0] * HALF_W + CX  # [N]
    py0 = p[:, 1] * HALF_H + CY
    bx0 = b[:, :, 0] * C.FIELD_W + px0.unsqueeze(1)  # [N, 64]
    by0 = b[:, :, 1] * C.FIELD_H + py0.unsqueeze(1)
    bvx = b[:, :, 2] * 200.0
    bvy = b[:, :, 3] * 200.0

    # 1. H1 & H12 straight-line scan over all 64 live bullets (step 1..12)
    steps_12 = torch.arange(1, 13, device=device, dtype=torch.float32)
    px_t = torch.clamp(px0[:, None, None] + steps_12[None, :, None] * (vx[None, None, :] * C.DT), X_MIN, X_MAX)
    py_t = torch.clamp(py0[:, None, None] + steps_12[None, :, None] * (vy[None, None, :] * C.DT), Y_MIN, Y_MAX)
    bx_t = bx0[:, None, :] + steps_12[None, :, None] * (bvx[:, None, :] * C.DT)
    by_t = by0[:, None, :] + steps_12[None, :, None] * (bvy[:, None, :] * C.DT)
    dx = bx_t.unsqueeze(2) - px_t.unsqueeze(3)  # [N, 12, 9, 64]
    dy = by_t.unsqueeze(2) - py_t.unsqueeze(3)
    d = torch.hypot(dx, dy) - HIT_RADIUS
    d = torch.where(live[:, None, None, :], d, torch.full_like(d, 999.0))
    step_min = d.min(dim=3).values  # [N, 12, 9]
    min_c12 = step_min.min(dim=1).values  # [N, 9]

    center_pull = -(p[:, 0:1] * unit[:, 0].unsqueeze(0) + p[:, 1:2] * unit[:, 1].unsqueeze(0)) * 1.5
    base = center_pull + torch.clamp(min_c12, -10.0, 28.0) * 0.25
    safe12 = min_c12 >= h12_margin
    is_critical = ~safe12.any(dim=-1)  # [N]

    # Normal rows default
    masked_base = torch.where(safe12, base, torch.full_like(base, -1e9))
    hard_targets = masked_base.argmax(dim=-1)  # [N]
    soft_logits = base - 8.0 * torch.clamp(h12_margin - min_c12, min=0.0)  # [N, 9]

    # 2. Critical rows: 81 two-stage turn trajectories (d1 -> d2) with absorbing stage-1 death
    crit_idx = is_critical.nonzero(as_tuple=False).squeeze(-1)
    m = int(crit_idx.numel())
    if m > 0:
        c_px0 = px0[crit_idx]
        c_py0 = py0[crit_idx]
        c_bx = bx0[crit_idx].clone()
        c_by = by0[crit_idx].clone()
        c_bvx = bvx[crit_idx]
        c_bvy = bvy[crit_idx]
        c_live = live[crit_idx]  # [M, 64]

        # Stage 1: [M, 9]
        px1 = c_px0.unsqueeze(1).expand(m, n_act).clone()
        py1 = c_py0.unsqueeze(1).expand(m, n_act).clone()
        min_c1 = torch.full((m, n_act), 999.0, device=device, dtype=torch.float32)
        h1_c = torch.full((m, n_act), 999.0, device=device, dtype=torch.float32)
        ttc1 = torch.full((m, n_act), float(d1), device=device, dtype=torch.float32)
        alive1 = torch.ones((m, n_act), device=device, dtype=torch.bool)

        for step in range(1, int(d1) + 1):
            px1 = torch.clamp(px1 + vx.unsqueeze(0) * C.DT, X_MIN, X_MAX)
            py1 = torch.clamp(py1 + vy.unsqueeze(0) * C.DT, Y_MIN, Y_MAX)
            c_bx = c_bx + c_bvx * C.DT
            c_by = c_by + c_bvy * C.DT
            sd = torch.hypot(c_bx.unsqueeze(1) - px1.unsqueeze(2), c_by.unsqueeze(1) - py1.unsqueeze(2)) - HIT_RADIUS
            sd = torch.where(c_live.unsqueeze(1), sd, torch.full_like(sd, 999.0))
            sm = sd.min(dim=2).values  # [M, 9]
            if step == 1:
                h1_c = sm
            min_c1 = torch.minimum(min_c1, sm)
            nd = alive1 & (sm <= 0.0)
            ttc1 = torch.where(nd, torch.full_like(ttc1, float(step - 1)), ttc1)
            alive1 = alive1 & (~nd)

        # Stage 1 -> Stage 2 handoff: [M, 9] -> [M, 81] via repeat_interleave(9)
        px2 = px1.repeat_interleave(n_act, dim=1)
        py2 = py1.repeat_interleave(n_act, dim=1)
        min_c2 = min_c1.repeat_interleave(n_act, dim=1)
        ttc2 = ttc1.repeat_interleave(n_act, dim=1)
        alive2 = alive1.repeat_interleave(n_act, dim=1)
        vx2 = vx.repeat(n_act).unsqueeze(0)  # [1, 81]
        vy2 = vy.repeat(n_act).unsqueeze(0)

        for step in range(1, int(d2) + 1):
            px2 = torch.clamp(px2 + vx2 * C.DT, X_MIN, X_MAX)
            py2 = torch.clamp(py2 + vy2 * C.DT, Y_MIN, Y_MAX)
            c_bx = c_bx + c_bvx * C.DT
            c_by = c_by + c_bvy * C.DT
            sd = torch.hypot(c_bx.unsqueeze(1) - px2.unsqueeze(2), c_by.unsqueeze(1) - py2.unsqueeze(2)) - HIT_RADIUS
            sd = torch.where(c_live.unsqueeze(1), sd, torch.full_like(sd, 999.0))
            sm = sd.min(dim=2).values  # [M, 81]
            min_c2 = torch.minimum(min_c2, sm)
            nd = alive2 & (sm <= 0.0)
            ttc2 = torch.where(nd, torch.full_like(ttc2, float(d1 + step - 1)), ttc2)
            alive2 = alive2 & (~nd)

        ttc2 = torch.where(alive2, torch.full_like(ttc2, float(d1 + d2)), ttc2)

        end_r = torch.hypot((px2 - CX) / HALF_W, (py2 - CY) / HALF_H)
        sc = ttc2 * 100.0 + torch.clamp(min_c2, -10.0, 28.0) * 0.4 - 2.0 * end_r
        best_a1 = sc.view(m, n_act, n_act).max(dim=2).values  # [M, 9]

        h1_safe = h1_c > 0.0
        any_h1_safe = h1_safe.any(dim=-1, keepdim=True)
        unsafe_mask = any_h1_safe & (~h1_safe)
        masked_best = torch.where(unsafe_mask, torch.full_like(best_a1, -1e9), best_a1)

        hard_targets[crit_idx] = masked_best.argmax(dim=-1)
        best_max = masked_best.max(dim=-1, keepdim=True).values
        scaled = torch.clamp((best_a1 - best_max) / float(soft_temp), min=-50.0, max=0.0)
        soft_logits[crit_idx] = torch.where(unsafe_mask, torch.full_like(scaled, -1e9), scaled)

    return hard_targets, soft_logits, is_critical
