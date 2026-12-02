"""Pv46 learner: short-horizon pure-hazard GAE + critical-weighted turn-escape DAgger + auxiliary PPO."""
from __future__ import annotations

import math
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F

from .model import PlayerV47
from qrokkun_ai.v46.teacher import compute_teacher_v46

GAMMA = 0.993
LAM = 0.97
REWARD_SCALE = 0.2
ACTOR_LR = 3e-4
CRITIC_LR = 1e-3
DAGGER_WEIGHT = 1.0
HARD_RATIO = 0.65
SOFT_RATIO = 0.35
CRITICAL_WEIGHT = 5.0
PPO_WEIGHT = 0.3
ENTROPY_COEF = 0.002
PPO_EPOCHS = 4
PPO_MINIBATCH = 512
PPO_CLIP = 0.2
MAX_GRAD_NORM = 1.0
TEACHER_CHUNK = 2048


def optimizers(
    net: PlayerV47, *, actor_lr: float = ACTOR_LR, critic_lr: float = CRITIC_LR
) -> tuple[torch.optim.Adam, torch.optim.Adam]:
    actor, critic = net.actor_parameters(), net.critic_parameters()
    a, c = {id(p) for p in actor}, {id(p) for p in critic}
    if not a or not c or a & c or a | c != {id(p) for p in net.parameters()}:
        raise ValueError("actor/critic ownership must be nonempty, disjoint and complete")
    return (
        torch.optim.Adam(net.actor_parameters(), lr=float(actor_lr)),
        torch.optim.Adam(net.critic_parameters(), lr=float(critic_lr)),
    )


def _explained_variance(returns: torch.Tensor, values: torch.Tensor) -> float:
    if int(returns.numel()) < 2:
        return 0.0
    var_y = float(returns.var(unbiased=False).item())
    if not math.isfinite(var_y) or var_y < 1e-12:
        return 0.0
    var_err = float((returns - values).var(unbiased=False).item())
    ev = 1.0 - var_err / var_y
    return float(ev) if math.isfinite(ev) else 0.0


@torch.no_grad()
def assemble_batch(
    trajs,
    net: PlayerV47,
    device: str | torch.device,
    *,
    gamma: float = GAMMA,
    lam: float = LAM,
    reward_scale: float = REWARD_SCALE,
    critical_weight: float = CRITICAL_WEIGHT,
    chunk_size: int = TEACHER_CHUNK,
) -> dict[str, object]:
    """Assemble rollout trajectories, compute short-horizon GAE, precompute parameter-free inputs & teacher targets."""
    if not trajs:
        raise ValueError("assemble_batch requires at least one trajectory")
    dev = torch.device(device)

    all_player = np.concatenate([ep.player for ep in trajs], axis=0)
    all_bullets = np.concatenate([ep.bullets for ep in trajs], axis=0)
    all_pad = np.concatenate([ep.pad for ep in trajs], axis=0)
    all_actions = np.concatenate([ep.actions for ep in trajs], axis=0)
    all_old_lp = np.concatenate([ep.log_probs for ep in trajs], axis=0)
    all_values = np.concatenate([ep.values for ep in trajs], axis=0)

    adv_list = []
    ret_list = []
    for ep in trajs:
        n_ep = int(ep.frames)
        adv = np.zeros(n_ep, dtype=np.float32)
        gae = 0.0
        for t in range(n_ep - 1, -1, -1):
            r = float(ep.rewards[t]) * float(reward_scale)
            done_t = bool(ep.dones[t])
            if t == n_ep - 1:
                next_val = 0.0 if done_t else float(ep.bootstrap_value)
                next_nonterm = 0.0 if done_t else 1.0
            else:
                next_val = float(ep.values[t + 1])
                next_nonterm = 0.0 if done_t else 1.0
            delta = r + float(gamma) * next_val * next_nonterm - float(ep.values[t])
            gae = delta + float(gamma) * float(lam) * next_nonterm * gae
            adv[t] = gae
        ret = adv + ep.values[:n_ep].astype(np.float32)
        adv_list.append(adv)
        ret_list.append(ret)

    player_t = torch.as_tensor(all_player, dtype=torch.float32, device=dev)
    bullets_t = torch.as_tensor(all_bullets, dtype=torch.float32, device=dev)
    pad_t = torch.as_tensor(all_pad, dtype=torch.bool, device=dev)
    actions_t = torch.as_tensor(all_actions, dtype=torch.long, device=dev)
    old_lp_t = torch.as_tensor(all_old_lp, dtype=torch.float32, device=dev)
    values_t = torch.as_tensor(all_values, dtype=torch.float32, device=dev)
    adv_t = torch.as_tensor(np.concatenate(adv_list, axis=0), dtype=torch.float32, device=dev)
    ret_t = torch.as_tensor(np.concatenate(ret_list, axis=0), dtype=torch.float32, device=dev)

    n_total = int(player_t.shape[0])
    if n_total <= 0:
        raise ValueError("assemble_batch produced 0 samples")

    # Chunked parameter-free precompute + teacher + pre-update diagnostics
    was_training = net.training
    net.eval()
    b_tok_chunks = []
    act_feat_chunks = []
    t_hard_chunks = []
    t_soft_chunks = []
    is_crit_chunks = []
    pre_pred_chunks = []
    h1_chunks = []

    for start in range(0, n_total, int(chunk_size)):
        end = min(start + int(chunk_size), n_total)
        p_c = player_t[start:end]
        b_c = bullets_t[start:end]
        m_c = pad_t[start:end]
        bt_c, af_c = net.precompute_inputs(p_c, b_c, m_c)
        th_c, ts_c, ic_c = compute_teacher_v46(p_c, b_c, m_c)
        from .diagnostics import h1_features
        h1_chunks.append(h1_features(p_c, b_c, m_c))
        dist_c, _ = net.forward_from_precomputed(p_c, bt_c, m_c, af_c)
        b_tok_chunks.append(bt_c)
        act_feat_chunks.append(af_c)
        t_hard_chunks.append(th_c)
        t_soft_chunks.append(ts_c)
        is_crit_chunks.append(ic_c)
        pre_pred_chunks.append(dist_c.logits.argmax(dim=-1))

    if was_training:
        net.train()

    b_tok_t = torch.cat(b_tok_chunks, dim=0)
    act_feat_t = torch.cat(act_feat_chunks, dim=0)
    t_hard_t = torch.cat(t_hard_chunks, dim=0)
    t_soft_t = torch.cat(t_soft_chunks, dim=0)
    is_crit_t = torch.cat(is_crit_chunks, dim=0)
    pre_pred_t = torch.cat(pre_pred_chunks, dim=0)

    # Whole-update normalized critical teacher weights (detached)
    w_raw = torch.where(
        is_crit_t,
        torch.full((n_total,), float(critical_weight), device=dev, dtype=torch.float32),
        torch.ones((n_total,), device=dev, dtype=torch.float32),
    )
    w_mean = w_raw.mean()
    w_norm = (w_raw / w_mean).detach()

    n_crit = int(is_crit_t.sum().item())
    crit_rate = float(n_crit / n_total)
    crit_weight_share = float((w_norm[is_crit_t].sum().item() / n_total) if n_crit > 0 else 0.0)
    agree_all = float((pre_pred_t == t_hard_t).float().mean().item())
    if n_crit > 0:
        agree_crit: float | None = float((pre_pred_t[is_crit_t] == t_hard_t[is_crit_t]).float().mean().item())
        # act_feat[:, a, 4] is safe_H1 (1.0 if cl_H1 > 0.0 else 0.0)
        crit_pred = pre_pred_t[is_crit_t]
        crit_safe_h1 = torch.cat(h1_chunks)[is_crit_t, :, 4]  # [M, 9]
        pred_is_h1_safe = crit_safe_h1.gather(1, crit_pred.unsqueeze(1)).squeeze(1) > 0.5
        h1_fatal_crit: float | None = float((~pred_is_h1_safe).float().mean().item())
    else:
        agree_crit = None
        h1_fatal_crit = None

    return {
        "player": player_t,
        "pad": pad_t,
        "b_tok": b_tok_t,
        "act_feat": act_feat_t,
        "actions": actions_t,
        "old_log_probs": old_lp_t,
        "values": values_t,
        "returns": ret_t,
        "advantages": adv_t,
        "teacher_hard": t_hard_t,
        "teacher_soft_logits": t_soft_t,
        "is_critical": is_crit_t,
        "teacher_weights": w_norm,
        "pre_diagnostics": {
            "n_critical": n_crit,
            "critical_rate": crit_rate,
            "critical_weight_share": crit_weight_share,
            "teacher_agreement_all": agree_all,
            "teacher_agreement_critical": agree_crit,
            "h1_fatal_rate_critical": h1_fatal_crit,
        },
    }


def train(
    net: PlayerV47,
    opt_actor: torch.optim.Optimizer,
    opt_critic: torch.optim.Optimizer,
    batch: dict[str, object],
    *,
    generator: torch.Generator,
    stop_check: Callable[[], bool] = lambda: False,
    epochs: int = PPO_EPOCHS,
    minibatch: int = PPO_MINIBATCH,
    dagger_weight: float = DAGGER_WEIGHT,
    hard_ratio: float = HARD_RATIO,
    soft_ratio: float = SOFT_RATIO,
    ppo_weight: float = PPO_WEIGHT,
    entropy_coef: float = ENTROPY_COEF,
    clip: float = PPO_CLIP,
    max_grad_norm: float = MAX_GRAD_NORM,
) -> dict[str, float | int | None]:
    """Run decoupled Actor (critical-weighted DAgger + auxiliary PPO) and Critic (0.5*MSE) update."""
    player: torch.Tensor = batch["player"]  # type: ignore[assignment]
    pad: torch.Tensor = batch["pad"]  # type: ignore[assignment]
    b_tok: torch.Tensor = batch["b_tok"]  # type: ignore[assignment]
    act_feat: torch.Tensor = batch["act_feat"]  # type: ignore[assignment]
    actions: torch.Tensor = batch["actions"]  # type: ignore[assignment]
    old_lp: torch.Tensor = batch["old_log_probs"]  # type: ignore[assignment]
    old_values: torch.Tensor = batch["values"]  # type: ignore[assignment]
    returns: torch.Tensor = batch["returns"]  # type: ignore[assignment]
    advantages: torch.Tensor = batch["advantages"]  # type: ignore[assignment]
    t_hard: torch.Tensor = batch["teacher_hard"]  # type: ignore[assignment]
    t_soft_logits: torch.Tensor = batch["teacher_soft_logits"]  # type: ignore[assignment]
    t_weights: torch.Tensor = batch["teacher_weights"]  # type: ignore[assignment]
    pre_diag: dict[str, object] = batch["pre_diagnostics"]  # type: ignore[assignment]

    n = int(player.shape[0])
    if n <= 0:
        raise ValueError("empty batch")
    for name, ten in (
        ("player", player),
        ("b_tok", b_tok),
        ("act_feat", act_feat),
        ("old_log_probs", old_lp),
        ("values", old_values),
        ("returns", returns),
        ("advantages", advantages),
        ("teacher_soft_logits", t_soft_logits),
        ("teacher_weights", t_weights),
    ):
        if not torch.isfinite(ten).all():
            raise FloatingPointError(f"non-finite input tensor: {name}")

    # Whole-update advantage standardization (matches v40/v44/v45 convention)
    adv_norm = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)
    ev = _explained_variance(returns, old_values)
    t_soft_probs = F.softmax(t_soft_logits, dim=-1)

    net.train()
    actor_params = net.actor_parameters()
    critic_params = net.critic_parameters()

    pl_sum = vl_sum = akl_sum = ent_sum = hce_sum = sce_sum = tl_sum = 0.0
    n_steps = 0

    for _ in range(int(epochs)):
        if stop_check():
            raise InterruptedError("owner stop")
        perm = torch.randperm(n, generator=generator, device=player.device)
        for start in range(0, n, int(minibatch)):
            if stop_check():
                raise InterruptedError("owner stop")
            mb = perm[start : start + int(minibatch)]
            dist, v_pred = net.forward_from_precomputed(player[mb], b_tok[mb], pad[mb], act_feat[mb])
            logits = dist.logits
            new_lp = dist.log_prob(actions[mb])
            log_ratio = new_lp - old_lp[mb]
            ratio = log_ratio.exp()
            adv_mb = adv_norm[mb]
            surr1 = ratio * adv_mb
            surr2 = torch.clamp(ratio, 1.0 - float(clip), 1.0 + float(clip)) * adv_mb
            ppo_policy_loss = -torch.minimum(surr1, surr2).mean()
            entropy = dist.entropy().mean()
            approx_kl = ((ratio - 1.0) - log_ratio).mean()

            hard_ce_row = F.cross_entropy(logits, t_hard[mb], reduction="none")
            log_probs = F.log_softmax(logits, dim=-1)
            soft_ce_row = -(t_soft_probs[mb] * log_probs).sum(dim=-1)
            w_mb = t_weights[mb]
            teacher_loss = ((float(hard_ratio) * hard_ce_row + float(soft_ratio) * soft_ce_row) * w_mb).mean()

            loss_actor = (
                float(dagger_weight) * teacher_loss
                + float(ppo_weight) * ppo_policy_loss
                - float(entropy_coef) * entropy
            )
            loss_critic = 0.5 * ((v_pred - returns[mb]) ** 2).mean()

            if not (torch.isfinite(loss_actor) and torch.isfinite(loss_critic)):
                raise FloatingPointError("non-finite actor or critic loss")

            opt_actor.zero_grad(set_to_none=True)
            loss_actor.backward()
            anorm = torch.nn.utils.clip_grad_norm_(actor_params, float(max_grad_norm))
            if not torch.isfinite(anorm):
                raise FloatingPointError("non-finite actor gradient norm")
            opt_actor.step()

            opt_critic.zero_grad(set_to_none=True)
            loss_critic.backward()
            cnorm = torch.nn.utils.clip_grad_norm_(critic_params, float(max_grad_norm))
            if not torch.isfinite(cnorm):
                raise FloatingPointError("non-finite critic gradient norm")
            opt_critic.step()

            pl_sum += float(ppo_policy_loss.detach().item())
            vl_sum += float(loss_critic.detach().item())
            akl_sum += float(approx_kl.detach().item())
            ent_sum += float(entropy.detach().item())
            hce_sum += float(hard_ce_row.mean().detach().item())
            sce_sum += float(soft_ce_row.mean().detach().item())
            tl_sum += float(teacher_loss.detach().item())
            n_steps += 1

    inv = 1.0 / max(n_steps, 1)
    return {
        "n_samples": n,
        "n_steps": n_steps,
        "policy_loss": pl_sum * inv,
        "value_loss": vl_sum * inv,
        "explained_variance": ev,
        "approx_kl": akl_sum * inv,
        "entropy": ent_sum * inv,
        "hard_ce": hce_sum * inv,
        "soft_ce": sce_sum * inv,
        "teacher_loss": tl_sum * inv,
        "n_critical": int(pre_diag["n_critical"]),
        "critical_rate": float(pre_diag["critical_rate"]),
        "critical_weight_share": float(pre_diag["critical_weight_share"]),
        "teacher_agreement_all": float(pre_diag["teacher_agreement_all"]),
        "teacher_agreement_critical": pre_diag["teacher_agreement_critical"],
        "h1_fatal_rate_critical": pre_diag["h1_fatal_rate_critical"],
    }
