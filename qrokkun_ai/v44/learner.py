"""Pv44 short-horizon GAE, iterative critic warmup, and reverse-KL-regularized PPO."""
from __future__ import annotations

from typing import Callable

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from qrokkun_ai.v31.core import EpisodeTrajectory, finite, ppo_backend, v21
from qrokkun_ai.v35.model import PlayerV35

GAMMA = 0.993
LAM = 0.97
REWARD_SCALE = 0.2
PPO_WEIGHT = 1.0
KL_COEF = 0.02
ENTROPY_COEF = 0.005
ACTOR_LR = 1e-4
CRITIC_LR = 1e-3


def optimizers(p: PlayerV35) -> tuple[torch.optim.Adam, torch.optim.Adam]:
    opt_actor = torch.optim.Adam(p.actor_parameters(), lr=ACTOR_LR, eps=1e-8)
    opt_critic = torch.optim.Adam(p.critic_parameters(), lr=CRITIC_LR, eps=1e-8)
    assert not opt_actor.state and not opt_critic.state
    return opt_actor, opt_critic


def assemble_batch(
    episodes: list[EpisodeTrajectory],
    p_dev: PlayerV35,
    device: str | torch.device,
    *,
    gamma: float = GAMMA,
    lam: float = LAM,
    reward_scale: float = REWARD_SCALE,
) -> dict[str, torch.Tensor]:
    dev = torch.device(device)
    non_empty = [ep for ep in episodes if ep.frames > 0]
    if not non_empty:
        raise ValueError("cannot assemble empty rollout batch")

    player_np = np.concatenate([ep.player for ep in non_empty], axis=0)
    bullets_np = np.concatenate([ep.bullets for ep in non_empty], axis=0)
    pad_np = np.concatenate([ep.pad for ep in non_empty], axis=0)
    actions_np = np.concatenate([ep.actions for ep in non_empty], axis=0)
    old_lp_np = np.concatenate([ep.log_probs for ep in non_empty], axis=0)
    values_np = np.concatenate([ep.values for ep in non_empty], axis=0)

    adv_parts: list[np.ndarray] = []
    ret_parts: list[np.ndarray] = []
    for ep in non_empty:
        n = ep.frames
        rews = [float(r) * reward_scale for r in ep.rewards]
        tail_val = float(ep.bootstrap_value) if ep.truncated else 0.0
        vals = [float(v) for v in ep.values] + [tail_val]
        dones = ep.dones
        running = 0.0
        adv_list = [0.0] * n
        for t in range(n - 1, -1, -1):
            mask = 0.0 if dones[t] else 1.0
            delta = rews[t] + gamma * vals[t + 1] * mask - vals[t]
            running = delta + gamma * lam * mask * running
            adv_list[t] = running
        adv_f32 = np.asarray(adv_list, dtype=np.float32)
        val_f32 = np.asarray(vals[:-1], dtype=np.float32)
        adv_parts.append(adv_f32)
        ret_parts.append(adv_f32 + val_f32)

    return {
        "player": torch.from_numpy(player_np).to(device=dev, dtype=torch.float32),
        "bullets": torch.from_numpy(bullets_np).to(device=dev, dtype=torch.float32),
        "pad": torch.from_numpy(pad_np).to(device=dev, dtype=torch.bool),
        "actions": torch.from_numpy(actions_np).to(device=dev, dtype=torch.int64),
        "old_log_probs": torch.from_numpy(old_lp_np).to(device=dev, dtype=torch.float32),
        "values": torch.from_numpy(values_np).to(device=dev, dtype=torch.float32),
        "advantages": torch.from_numpy(np.concatenate(adv_parts, axis=0)).to(
            device=dev, dtype=torch.float32
        ),
        "returns": torch.from_numpy(np.concatenate(ret_parts, axis=0)).to(
            device=dev, dtype=torch.float32
        ),
    }


def warmup_critic(
    net: PlayerV35,
    opt_critic: torch.optim.Optimizer,
    batch: dict[str, torch.Tensor],
    *,
    generator: torch.Generator,
    stop_check: Callable[[], bool] = lambda: False,
    minibatch: int = v21.PPO_MINIBATCH,
) -> dict[str, object]:
    """Optimize only the critic on short-horizon lambda-returns while keeping the actor frozen."""
    net.train()
    player, bullets, pad = batch["player"], batch["bullets"], batch["pad"]
    old_values, returns = batch["values"], batch["returns"]
    actor_params = net.actor_parameters()
    critic_params = net.critic_parameters()
    n_samples = int(player.shape[0])
    if n_samples <= 0:
        raise ValueError("cannot run critic warmup on empty batch")

    saved_req_grad = [p.requires_grad for p in actor_params]
    for p in actor_params:
        p.requires_grad_(False)

    dev = player.device
    vl_sum = torch.zeros((), dtype=torch.float64, device=dev)
    nonfinite_flag = torch.zeros((), dtype=torch.bool, device=dev)
    seen = 0

    try:
        with torch.no_grad():
            all_feat = net.features(player, bullets, pad)

        for _ in range(v21.PPO_EPOCHS):
            if stop_check():
                raise InterruptedError("owner stop")
            perm = torch.randperm(n_samples, device=dev, generator=generator)
            for start in range(0, n_samples, minibatch):
                mb = perm[start : start + minibatch]
                feat = all_feat[mb]
                # Explicit 1D shape [B] even when B == 1 to prevent [B, 1] vs [B] broadcasting.
                v_pred = net.value_head(net.value_body(feat)).squeeze(-1)
                value_loss = F.mse_loss(v_pred, returns[mb])

                opt_critic.zero_grad()
                value_loss.backward()
                c_norm = nn.utils.clip_grad_norm_(
                    critic_params, v21.PPO_MAX_GRAD_NORM, error_if_nonfinite=False
                )
                opt_critic.step()

                with torch.no_grad():
                    bs = int(mb.shape[0])
                    vl_sum = vl_sum + value_loss.to(torch.float64) * bs
                    nonfinite_flag = (
                        nonfinite_flag
                        | (~torch.isfinite(c_norm))
                        | (~torch.isfinite(value_loss))
                    )
                    seen += bs
    finally:
        for p, req in zip(actor_params, saved_req_grad):
            p.requires_grad_(req)

    if bool(nonfinite_flag.item()):
        raise FloatingPointError("critic warmup non-finite loss or grad")
    finite(net.state_dict())

    with torch.no_grad():
        ret_var = torch.var(returns, unbiased=False)
        ev = float(1.0 - torch.var(returns - old_values, unbiased=False) / (ret_var + 1e-8))
        ret_mean = float(returns.mean().item())
        ret_std = float(returns.std(unbiased=False).item())
        val_mean = float(old_values.mean().item())
        val_std = float(old_values.std(unbiased=False).item())

    return {
        **ppo_backend(dev),
        "value_loss": float(vl_sum.item()) / max(seen, 1),
        "explained_variance": ev,
        "return_mean": ret_mean,
        "return_std": ret_std,
        "value_mean": val_mean,
        "value_std": val_std,
        "n_samples": n_samples,
    }


def train(
    net: PlayerV35,
    ref_model: PlayerV35,
    opt_actor: torch.optim.Optimizer,
    opt_critic: torch.optim.Optimizer,
    batch: dict[str, torch.Tensor],
    *,
    generator: torch.Generator,
    stop_check: Callable[[], bool] = lambda: False,
    ppo_weight: float = PPO_WEIGHT,
    kl_coef: float = KL_COEF,
    entropy_coef: float = ENTROPY_COEF,
    minibatch: int = v21.PPO_MINIBATCH,
) -> dict[str, object]:
    """Single-stream hoisted-feature PPO with weak reverse KL(pi || pi_ref) anchor and no teacher CE."""
    if ref_model.training or any(p.requires_grad for p in ref_model.parameters()):
        raise ValueError("reference policy must be frozen and in eval mode")

    net.train()
    player, bullets, pad = batch["player"], batch["bullets"], batch["pad"]
    actions, old_lp = batch["actions"], batch["old_log_probs"]
    old_values, returns = batch["values"], batch["returns"]
    raw_adv = batch["advantages"]
    advantages = (raw_adv - raw_adv.mean()) / (raw_adv.std(unbiased=False) + 1e-8)

    actor_params = net.actor_parameters()
    critic_params = net.critic_parameters()
    n_samples = int(player.shape[0])
    if n_samples <= 0:
        raise ValueError("cannot train on empty batch")

    # Hoist parameter-free kinematic clearance features and frozen reference policy log-probs once.
    with torch.no_grad():
        all_feat = net.features(player, bullets, pad)
        ref_logits = ref_model.policy_head(ref_model.policy_body(all_feat))
        if ref_logits.shape != (n_samples, 9) or not torch.isfinite(ref_logits).all():
            raise ValueError("finite nine-way reference policy logits required")
        all_ref_log_probs = F.log_softmax(ref_logits, dim=-1)
        all_ref_actions = ref_logits.argmax(dim=-1)

    dev = player.device
    pl_sum = torch.zeros((), dtype=torch.float64, device=dev)
    vl_sum = torch.zeros((), dtype=torch.float64, device=dev)
    kl_ref_sum = torch.zeros((), dtype=torch.float64, device=dev)
    ent_sum = torch.zeros((), dtype=torch.float64, device=dev)
    kl_sum = torch.zeros((), dtype=torch.float64, device=dev)
    agr_sum = torch.zeros((), dtype=torch.float64, device=dev)
    nonfinite_flag = torch.zeros((), dtype=torch.bool, device=dev)
    seen = 0

    for _ in range(v21.PPO_EPOCHS):
        if stop_check():
            raise InterruptedError("owner stop")
        perm = torch.randperm(n_samples, device=dev, generator=generator)
        for start in range(0, n_samples, minibatch):
            mb = perm[start : start + minibatch]
            feat = all_feat[mb]

            logits = net.policy_head(net.policy_body(feat))
            log_probs = F.log_softmax(logits, dim=-1)
            probs = log_probs.exp()
            log_prob = log_probs.gather(-1, actions[mb].unsqueeze(-1)).squeeze(-1)

            ratio = torch.exp(log_prob - old_lp[mb])
            surr1 = ratio * advantages[mb]
            surr2 = (
                torch.clamp(ratio, 1.0 - v21.PPO_CLIP, 1.0 + v21.PPO_CLIP)
                * advantages[mb]
            )
            policy_loss = -torch.min(surr1, surr2).mean()
            entropy = -(probs * log_probs).sum(dim=-1).mean()
            kl_ref = (probs * (log_probs - all_ref_log_probs[mb])).sum(dim=-1).mean()

            actor_loss = (
                ppo_weight * policy_loss + kl_coef * kl_ref - entropy_coef * entropy
            )

            v_pred = net.value_head(net.value_body(feat)).squeeze(-1)
            value_loss = F.mse_loss(v_pred, returns[mb])

            opt_actor.zero_grad()
            opt_critic.zero_grad()
            actor_loss.backward()
            value_loss.backward()

            a_norm = nn.utils.clip_grad_norm_(
                actor_params, v21.PPO_MAX_GRAD_NORM, error_if_nonfinite=False
            )
            c_norm = nn.utils.clip_grad_norm_(
                critic_params, v21.PPO_MAX_GRAD_NORM, error_if_nonfinite=False
            )
            opt_actor.step()
            opt_critic.step()

            with torch.no_grad():
                bs = int(mb.shape[0])
                pl_sum = pl_sum + policy_loss.to(torch.float64) * bs
                vl_sum = vl_sum + value_loss.to(torch.float64) * bs
                kl_ref_sum = kl_ref_sum + kl_ref.to(torch.float64) * bs
                ent_sum = ent_sum + entropy.to(torch.float64) * bs
                kl_sum = kl_sum + (old_lp[mb] - log_prob).mean().to(torch.float64) * bs
                agr_sum = (
                    agr_sum
                    + (logits.argmax(dim=-1) == all_ref_actions[mb])
                    .float()
                    .sum()
                    .to(torch.float64)
                )
                nonfinite_flag = (
                    nonfinite_flag
                    | (~torch.isfinite(a_norm))
                    | (~torch.isfinite(c_norm))
                    | (~torch.isfinite(actor_loss))
                    | (~torch.isfinite(value_loss))
                )
                seen += bs

    if bool(nonfinite_flag.item()):
        raise FloatingPointError("PPO non-finite loss or grad")
    finite(net.state_dict())

    with torch.no_grad():
        ret_var = torch.var(returns)
        ev = float(1.0 - torch.var(returns - old_values) / (ret_var + 1e-8))

    denom = max(seen, 1)
    return {
        **ppo_backend(dev),
        "policy_loss": float(pl_sum.item()) / denom,
        "value_loss": float(vl_sum.item()) / denom,
        "kl_ref": float(kl_ref_sum.item()) / denom,
        "entropy": float(ent_sum.item()) / denom,
        "approx_kl": float(kl_sum.item()) / denom,
        "ref_agreement": float(agr_sum.item()) / denom,
        "explained_variance": ev,
        "n_samples": n_samples,
    }
