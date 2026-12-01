"""Pv44 episode rollout loop with strengthened terminal death penalty (-5.0)."""
from __future__ import annotations

import math
import time
from typing import Callable

import numpy as np
import torch

from qrokkun_ai.v31.core import (
    P_OFFSET,
    S_TRAIN_OFFSET,
    S_VAL_OFFSET,
    Spawner,
    _alloc_local_slot,
    sample_spawner_action,
)
from qrokkun_ai.v35.adapter import encode_obs as encode_obs_fast
from qrokkun_ai.v35.model import PlayerV35 as PlayerV21
from qrokkun_ai.v37.world import LearnedEnv

DEATH_PENALTY_V44 = 5.0


def shaped_reward_v44(env: LearnedEnv, base: float, done: bool) -> float:
    """Zero-inertia per-step survival reward + clearance shaping + strengthened death penalty."""
    r = float(base)
    if env.bullets:
        d2 = min((b.x - env.px) ** 2 + (b.y - env.py) ** 2 for b in env.bullets)
        r += 0.003 * min(math.sqrt(d2) / 80.0, 1.0)
    if done and env.dead:
        r -= DEATH_PENALTY_V44
    return r


@torch.no_grad()
def run_episode(
    p_cpu: PlayerV21,
    s_cpu: Spawner,
    seed: int,
    cap: int,
    *,
    validation: bool = False,
    stop_check: Callable[[], bool] = lambda: False,
    slot_arrays: dict[str, np.ndarray] | None = None,
) -> tuple[dict[str, object], dict[str, np.ndarray]]:
    episode_started = time.perf_counter()
    p_cpu.eval()
    s_cpu.eval()
    ep_seed = int(seed)
    p_gen = torch.Generator(device="cpu").manual_seed(ep_seed + P_OFFSET)
    s_gen = torch.Generator(device="cpu").manual_seed(
        ep_seed + (S_VAL_OFFSET if validation else S_TRAIN_OFFSET)
    )

    env = LearnedEnv(lambda obs: sample_spawner_action(s_cpu, obs, s_gen, False), seed=ep_seed)
    env.reset(seed=ep_seed)

    buf = _alloc_local_slot(cap) if slot_arrays is None else slot_arrays
    pl_arr = buf["player"]
    bu_arr = buf["bullets"]
    pa_arr = buf["pad"]
    ac_arr = buf["actions"]
    lp_arr = buf["log_probs"]
    va_arr = buf["values"]
    rw_arr = buf["rewards"]
    dn_arr = buf["dones"]

    obs = encode_obs_fast(env)
    n_frames = 0
    done = False
    elapsed = float(env.elapsed)

    for f in range(cap):
        if (f & 63) == 0 and stop_check():
            raise InterruptedError("owner stop")
        pl_arr[f] = obs[0]
        bu_arr[f] = obs[1]
        pa_arr[f] = obs[2]

        pt = torch.from_numpy(obs[0]).unsqueeze(0)
        bt = torch.from_numpy(obs[1]).unsqueeze(0)
        mt = torch.from_numpy(obs[2]).unsqueeze(0)

        if validation:
            dist = p_cpu.forward_policy(pt, bt, mt)
            act = int(dist.logits.argmax(-1).item())
            lp_val = 0.0
            v_val = 0.0
        else:
            dist, val = p_cpu(pt, bt, mt)
            act_t = torch.multinomial(dist.probs[0], 1, generator=p_gen)
            act = int(act_t.item())
            lp_val = float(dist.log_prob(act_t)[0].item())
            v_val = float(val[0].item())

        _, base, done_raw, info = env.step(act)
        done = bool(done_raw)
        elapsed = float(info.get("elapsed", env.elapsed))
        reward = float(shaped_reward_v44(env, float(base), done))

        ac_arr[f] = act
        lp_arr[f] = lp_val
        va_arr[f] = v_val
        rw_arr[f] = reward
        dn_arr[f] = done
        n_frames = f + 1

        if done:
            break
        obs = encode_obs_fast(env)

    if done:
        terminated = True
        censored = False
        truncated = False
        bootstrap = 0.0
    else:
        terminated = False
        censored = True
        truncated = True
        if validation:
            bootstrap = 0.0
        else:
            pt = torch.from_numpy(obs[0]).unsqueeze(0)
            bt = torch.from_numpy(obs[1]).unsqueeze(0)
            mt = torch.from_numpy(obs[2]).unsqueeze(0)
            bootstrap = float(p_cpu.forward_value(pt, bt, mt)[0].item())

    meta = {
        "pure_rollout_s": time.perf_counter() - episode_started,
        "seed": ep_seed,
        "frames": n_frames,
        "terminated": terminated,
        "censored": censored,
        "truncated": truncated,
        "bootstrap_value": bootstrap,
        "elapsed": elapsed,
    }
    return meta, buf
