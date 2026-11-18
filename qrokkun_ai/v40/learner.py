"""Attributed static v31.core assemble_batch/train; only teacher targets and CE removed.
H12 parameter-free clearance features remain. Numerical PPO/GAE ordering retained.
"""
from __future__ import annotations
from typing import Callable
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from qrokkun_ai.v31.core import EpisodeTrajectory, finite, ppo_backend, v21
from qrokkun_ai.v35.model import PlayerV35 as PlayerV21

def assemble_batch(
    episodes: list[EpisodeTrajectory],
    p_dev: PlayerV21,
    device: str | torch.device,
    *,
    gamma: float = 0.9995,
    lam: float = 0.999,
    reward_scale: float = 0.05,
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

    player_t = torch.from_numpy(player_np).to(device=dev, dtype=torch.float32)
    bullets_t = torch.from_numpy(bullets_np).to(device=dev, dtype=torch.float32)
    pad_t = torch.from_numpy(pad_np).to(device=dev, dtype=torch.bool)
    actions_t = torch.from_numpy(actions_np).to(device=dev, dtype=torch.int64)
    old_lp_t = torch.from_numpy(old_lp_np).to(device=dev, dtype=torch.float32)
    values_t = torch.from_numpy(values_np).to(device=dev, dtype=torch.float32)
    adv_t = torch.from_numpy(np.concatenate(adv_parts, axis=0)).to(device=dev, dtype=torch.float32)
    ret_t = torch.from_numpy(np.concatenate(ret_parts, axis=0)).to(device=dev, dtype=torch.float32)


    return {
        "player": player_t,
        "bullets": bullets_t,
        "pad": pad_t,
        "actions": actions_t,
        "old_log_probs": old_lp_t,
        "values": values_t,
        "advantages": adv_t,
        "returns": ret_t,
    }


def train(
    net: PlayerV21,
    opt_actor: torch.optim.Optimizer,
    opt_critic: torch.optim.Optimizer,
    batch: dict[str, torch.Tensor],
    *,
    generator: torch.Generator,
    stop_check: Callable[[], bool] = lambda: False,
    ppo_weight: float = 0.3,
    entropy_coef: float = 0.005,
    minibatch: int = v21.PPO_MINIBATCH,
) -> dict[str, object]:
    net.train()
    player, bullets, pad = batch["player"], batch["bullets"], batch["pad"]
    actions, old_lp = batch["actions"], batch["old_log_probs"]
    old_values, returns = batch["values"], batch["returns"]
    raw_adv = batch["advantages"]
    advantages = (raw_adv - raw_adv.mean()) / (raw_adv.std(unbiased=False) + 1e-8)

    actor_params = net.actor_parameters()
    critic_params = net.critic_parameters()
    n_samples = int(player.shape[0])

    # Hoist parameter-free kinematic clearance features once before epochs.
    with torch.no_grad():
        all_feat = net.features(player, bullets, pad)

    dev = player.device
    pl_sum = torch.zeros((), dtype=torch.float64, device=dev)
    vl_sum = torch.zeros((), dtype=torch.float64, device=dev)
    kl_sum = torch.zeros((), dtype=torch.float64, device=dev)
    nonfinite_flag = torch.zeros((), dtype=torch.bool, device=dev)
    seen = 0

    for _ in range(v21.PPO_EPOCHS):
        if stop_check():
            raise InterruptedError("owner stop")
        perm = torch.randperm(n_samples, device=dev, generator=generator)
        for start in range(0, n_samples, minibatch):
            mb = perm[start : start + minibatch]
            feat = all_feat[mb]

            dist = torch.distributions.Categorical(
                logits=net.policy_head(net.policy_body(feat)), validate_args=False
            )
            log_prob = dist.log_prob(actions[mb])
            ratio = torch.exp(log_prob - old_lp[mb])
            surr1 = ratio * advantages[mb]
            surr2 = torch.clamp(ratio, 1.0 - v21.PPO_CLIP, 1.0 + v21.PPO_CLIP) * advantages[mb]
            policy_loss = -torch.min(surr1, surr2).mean()
            entropy = dist.entropy().mean()

            actor_loss = ppo_weight * policy_loss - entropy_coef * entropy

            v_pred = net.value_head(net.value_body(feat)).squeeze(-1)
            value_loss = F.mse_loss(v_pred, returns[mb])

            opt_actor.zero_grad()
            opt_critic.zero_grad()
            actor_loss.backward()
            value_loss.backward()

            a_norm = nn.utils.clip_grad_norm_(actor_params, v21.PPO_MAX_GRAD_NORM, error_if_nonfinite=False)
            c_norm = nn.utils.clip_grad_norm_(critic_params, v21.PPO_MAX_GRAD_NORM, error_if_nonfinite=False)
            opt_actor.step()
            opt_critic.step()

            with torch.no_grad():
                bs = int(mb.shape[0])
                pl_sum = pl_sum + policy_loss.to(torch.float64) * bs
                vl_sum = vl_sum + value_loss.to(torch.float64) * bs
                kl_sum = kl_sum + (old_lp[mb] - log_prob).mean().to(torch.float64) * bs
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
        "approx_kl": float(kl_sum.item()) / denom,
        "explained_variance": ev,
        "n_samples": n_samples,
    }
