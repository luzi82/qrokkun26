"""Pv46 training entrypoint: Set-Attention Multi-Horizon Pure NN + 106s Turn-Escape DAgger + Short-Horizon PPO."""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import signal
import sys
import time
from pathlib import Path

import numpy as np
import torch

from qrokkun_ai.v21.agents.player_v21 import state_dict_sha256
from qrokkun_ai.v24.core import file_hash
from qrokkun_ai.v31 import core
from qrokkun_ai.v37.run import ckpt_name, json_write, sync_cuda

from . import learner
from .adapter import EpisodePool, runtime
from .episode import DEATH_PENALTY, DISTANCE_SHAPING_COEF
from .fingerprint import source_digest
from .initialization import actor_state_sha, critic_state_sha, locked_spawner, random_player_v46
from .protocol import RL_SCHEDULE, SCHEDULE, archive_source, consume_control, training_seeds
from .roles import arm_contract


def arm_hyperparameters(role: str = "Pv46") -> dict:
    c = arm_contract(role)
    return {
        "dagger_weight": c["dagger_weight"],
        "hard_ratio": c["hard_ratio"],
        "soft_ratio": c["soft_ratio"],
        "critical_weight": c["critical_weight"],
        "ppo_weight": c["ppo_weight"],
        "entropy_coef": c["entropy_coef"],
        "gamma": c["gamma"],
        "lam": c["lam"],
        "death_penalty": c["death_penalty"],
        "distance_shaping_coef": c["distance_shaping_coef"],
        "reward_scale": c["reward_scale"],
        "actor_lr": c["actor_lr"],
        "critic_lr": c["critic_lr"],
        "epochs": c["epochs"],
        "minibatch": c["minibatch"],
        "clip": c["clip"],
        "max_grad_norm": c["max_grad_norm"],
    }


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    for name in (
        "out-dir",
        "source-commit",
        "spawner-checkpoint",
        "control-dir",
        "control-pins",
        "scratch",
        "stop-path",
    ):
        p.add_argument("--" + name, required=True)
    p.add_argument("--deadline-epoch", required=True, type=float)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--device", default="cuda")
    return p


def validate_inputs(a) -> Path:
    scratch = Path(a.scratch).resolve()
    if not scratch.is_dir() or str(scratch).startswith("/mnt/"):
        raise ValueError("scratch must be an existing local directory")
    if not math.isfinite(a.deadline_epoch) or not 0 < a.deadline_epoch - time.time() <= 57600:
        raise ValueError("finite future deadline within 16h required")
    if Path(a.stop_path).exists():
        raise InterruptedError("owner STOP")
    if not a.smoke and a.device != "cuda":
        raise ValueError("formal requires CUDA")
    return scratch


def adam_steps(optimizer: torch.optim.Optimizer) -> int:
    return max((int(x["step"]) for x in optimizer.state.values()), default=0)


def execute(a, role: str = "Pv46") -> int:
    contract = arm_contract(role)
    version = role.lower()
    scratch = validate_inputs(a)
    total_start = time.perf_counter()
    cpu_start = time.process_time()
    timing: dict[str, float] = {"checkpoint_s": 0.0, "validation_s": 0.0}
    ordinary_actor = ordinary_critic = 0

    if a.smoke:
        updates, episodes, cap, workers, nval, cadence = 2, 3, 180, 2, 2, 1
    else:
        updates = int(contract["updates"])
        episodes = int(contract["episodes"])
        cap = int(contract["cap"])
        workers = int(contract["workers"])
        nval = 16
        cadence = 10

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=False)
    stop: list = []
    errors: list[str] = []
    pool = None
    completed = 0
    handlers: dict = {}
    last_stop_poll = 0.0
    original_threads = torch.get_num_threads()
    original_affinity = os.sched_getaffinity(0)

    def stopped() -> bool:
        nonlocal last_stop_poll
        if time.time() >= a.deadline_epoch and "deadline" not in stop:
            stop.append("deadline")
        now = time.monotonic()
        if now - last_stop_poll >= 0.25:
            last_stop_poll = now
            if Path(a.stop_path).exists() and "owner STOP" not in stop:
                stop.append("owner STOP")
        if stop and pool is not None:
            pool.stop_event.set()
        return bool(stop)

    def check() -> None:
        if stopped():
            raise InterruptedError("owner stop")

    def on_stop(sig, *_) -> None:
        stop.append(sig)
        if pool is not None:
            pool.stop_event.set()

    def status(state: str) -> None:
        json_write(
            out / "status.json",
            {
                "status": state,
                "completed_updates": completed,
                "target_updates": updates,
                "errors": errors,
                "owner_stop": stop,
            },
        )

    try:
        for sig in (signal.SIGINT, signal.SIGTERM):
            handlers[sig] = signal.signal(sig, on_stop)

        archive_source(a.source_commit, out / "source.tar")
        pins = consume_control(a.control_dir, a.control_pins, stopped)
        check()
        timing["preflight_s"] = time.perf_counter() - total_start

        startup_start = time.perf_counter()
        core.configure_runtime("cpu")

        arch_spec = contract["architecture_spec"]
        p = random_player_v46(
            seed=int(contract["seed"]),
            hidden=int(arch_spec["hidden"]),
            bullet_embed_dim=int(arch_spec["bullet_embed_dim"]),
            attn_heads=int(arch_spec["attn_heads"]),
            action_hidden=int(arch_spec["action_hidden"]),
        )
        initial_sha = state_dict_sha256(p.state_dict())
        if initial_sha != contract["initial_player_state_sha"]:
            raise ValueError(
                f"initial PlayerV46 state hash mismatch: {initial_sha} != {contract['initial_player_state_sha']}"
            )

        s_file_sha = file_hash(a.spawner_checkpoint)
        if not a.smoke and s_file_sha != contract["spawner_file_sha"]:
            raise ValueError(f"frozen S file hash mismatch: {s_file_sha} != {contract['spawner_file_sha']}")
        local_s = scratch / f"pv46-spawner-{s_file_sha}.pt"
        if not local_s.exists():
            shutil.copyfile(a.spawner_checkpoint, local_s)
        if file_hash(local_s) != s_file_sha:
            raise ValueError("local S copy hash mismatch")
        s = locked_spawner(local_s)
        frozen_s_sha = state_dict_sha256(s.state_dict())
        if not a.smoke and frozen_s_sha != contract["spawner_state_sha"]:
            raise ValueError(f"frozen S state hash mismatch: {frozen_s_sha} != {contract['spawner_state_sha']}")

        seed = int(contract["seed"])
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        oa, oc = learner.optimizers(p, actor_lr=contract["actor_lr"], critic_lr=contract["critic_lr"])
        perm_base = int(contract["rng_offsets"]["perm_seed_base"])

        boundaries = sorted({0, *range(cadence, updates + 1, cadence), updates})
        rl_boundaries = [u for u in boundaries if u > 0]
        digest = source_digest()
        semantic = {
            "schema": f"{version}_smoke_v1" if a.smoke else f"{version}_manifest_v1",
            "nonformal": bool(a.smoke),
            "source_commit": a.source_commit,
            "source_tree_sha": digest,
            "updates": updates,
            "episodes": episodes,
            "cap": cap,
            "workers": workers,
            "seed": seed,
            "validation": nval,
            "observation_mode": contract["observation_mode"],
            "architecture": p.architecture_metadata(),
            "architecture_spec": arch_spec,
            "teacher_spec": contract["teacher_spec"],
            "hyperparameters": arm_hyperparameters(role),
            "dagger_weight": contract["dagger_weight"],
            "hard_ratio": contract["hard_ratio"],
            "soft_ratio": contract["soft_ratio"],
            "critical_weight": contract["critical_weight"],
            "ppo_weight": contract["ppo_weight"],
            "entropy_coef": contract["entropy_coef"],
            "gamma": contract["gamma"],
            "lam": contract["lam"],
            "death_penalty": float(DEATH_PENALTY),
            "distance_shaping_coef": float(DISTANCE_SHAPING_COEF),
            "reward_scale": contract["reward_scale"],
            "actor_lr": contract["actor_lr"],
            "critic_lr": contract["critic_lr"],
            "epochs": contract["epochs"],
            "minibatch": contract["minibatch"],
            "clip": contract["clip"],
            "max_grad_norm": contract["max_grad_norm"],
            "rng_offsets": contract["rng_offsets"],
            "fresh_adam": True,
            "initial_player_state_sha": initial_sha,
            "spawner_file_sha": s_file_sha,
            "spawner_state_sha": frozen_s_sha,
            "inputs": {"spawner": s_file_sha},
            "control_pin": pins,
            "control_pins_path": str(Path(a.control_pins).resolve()),
            "control_pins_sha": file_hash(a.control_pins),
            "difficulty_train": 0,
            "difficulty_validation": 0,
            "checkpoint_boundaries": boundaries,
            "validation_boundaries": boundaries,
            "best_selection_boundaries": rl_boundaries,
        }
        json_write(
            out / "manifest.json",
            {"arm": role, "semantic": semantic, "source_archive_sha": file_hash(out / "source.tar")},
        )

        pool = EpisodePool(
            search=False,
            root=out / "cache",
            stats_path=out / "workers.json",
            p_template=p,
            s_cpu=s,
            max_slots=max(episodes, nval),
            max_cap=cap,
            workers=workers,
            pin_cores="off" if a.smoke else "on",
            stop_check=stopped,
        )
        learner_cpu = core.select_learner_cpu("off" if a.smoke else "on", strict=not a.smoke)
        if learner_cpu is not None:
            os.sched_setaffinity(0, {int(learner_cpu)})

        best: int | None = None
        best_total = -1
        latest = -1
        checkpoint_states: dict[str, str] = {}

        def boundary(u: int) -> None:
            nonlocal best, best_total, latest
            check()
            needed = core.estimate_bytes(472, sum(v >= u for v in boundaries))
            if shutil.disk_usage(out).free < needed:
                raise OSError("checkpoint disk space guard")
            checkpoint_start = time.perf_counter()
            core.finite(p.state_dict())
            st_sha = state_dict_sha256(p.state_dict())
            checkpoint_states[ckpt_name(u)] = st_sha
            torch.save(
                {
                    "state_sha": st_sha,
                    "actor_state_sha": actor_state_sha(p),
                    "critic_state_sha": critic_state_sha(p),
                    "schema": f"{version}_checkpoint_v1",
                    "arm": role,
                    "update": u,
                    "architecture": p.architecture_metadata(),
                    "source_tree_sha": digest,
                    "model": {k: v.detach().cpu() for k, v in p.state_dict().items()},
                    "actor": oa.state_dict(),
                    "critic": oc.state_dict(),
                    "torch_rng_state": torch.get_rng_state(),
                    "rng_metadata": {
                        "python": random.getstate(),
                        "numpy": np.random.get_state(),
                        "torch_cpu": torch.get_rng_state(),
                        "torch_cuda": (
                            torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else []
                        ),
                    },
                },
                out / ckpt_name(u),
            )
            timing["checkpoint_s"] += time.perf_counter() - checkpoint_start

            validation_start = time.perf_counter()
            rows = pool.collect(list(range(600000, 600000 + nval)), cap, validation=True, stop_check=stopped)
            if [ep.summary()["seed"] for ep in rows] != list(range(600000, 600000 + nval)):
                raise ValueError("exact validation coverage")
            total = sum(ep.frames for ep in rows)
            # RL-only BEST selection: strictly exclude u=0 (earliest tie-break via strict >)
            if u > 0 and total > best_total:
                best, best_total = u, total
            timing["validation_s"] += time.perf_counter() - validation_start
            latest = u
            json_write(
                out / f"evaluation-{u:06d}.json",
                {
                    "update": u,
                    "total_frames": total,
                    "episodes": [dict(**ep.summary(), cap_frames=cap) for ep in rows],
                },
            )
            ptrs = [("initial", 0), ("latest", u)]
            if best is not None:
                ptrs.append(("best", best))
            if u == updates:
                ptrs.append(("terminal", u))
            for label, v in ptrs:
                json_write(out / f"{label}.json", {"update": v, "checkpoint": ckpt_name(v)})

        timing["startup_s"] = time.perf_counter() - startup_start
        pool.sync_weights(p.state_dict(), policy_version=0, stop_check=stopped)
        boundary(0)

        # Initialize learner device after u=0 CPU baseline
        check()
        core.configure_runtime(a.device)
        p = p.to(a.device)
        oa, oc = learner.optimizers(p, actor_lr=contract["actor_lr"], critic_lr=contract["critic_lr"])
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        epochs = int(contract["epochs"])
        minibatch = int(contract["minibatch"])

        for u in range(1, updates + 1):
            check()
            start = time.perf_counter()
            seeds = training_seeds(u, episodes)
            json_write(
                out / "attempt.json",
                {
                    "update": u,
                    "seeds": seeds,
                    "attempted_episodes": len(seeds),
                    "completed_episodes": None,
                    "status": "collecting",
                },
            )
            trajs = pool.collect(seeds, cap, validation=False, stop_check=stopped)
            json_write(
                out / "attempt.json",
                {
                    "update": u,
                    "seeds": seeds,
                    "attempted_episodes": len(seeds),
                    "completed_episodes": len(trajs),
                    "status": "collected",
                },
            )
            if [ep.summary()["seed"] for ep in trajs] != seeds:
                raise ValueError("exact training episode coverage")
            rollout_s = time.perf_counter() - start

            batch_start = time.perf_counter()
            batch = learner.assemble_batch(
                trajs,
                p,
                a.device,
                gamma=float(contract["gamma"]),
                lam=float(contract["lam"]),
                reward_scale=float(contract["reward_scale"]),
                critical_weight=float(contract["critical_weight"]),
            )
            batch_s = time.perf_counter() - batch_start

            before = (adam_steps(oa), adam_steps(oc))
            ppo_start = time.perf_counter()
            gen = torch.Generator(device=a.device).manual_seed(perm_base + u)
            metrics = learner.train(
                p,
                oa,
                oc,
                batch,
                generator=gen,
                stop_check=stopped,
                epochs=epochs,
                minibatch=minibatch,
                dagger_weight=float(contract["dagger_weight"]),
                hard_ratio=float(contract["hard_ratio"]),
                soft_ratio=float(contract["soft_ratio"]),
                ppo_weight=float(contract["ppo_weight"]),
                entropy_coef=float(contract["entropy_coef"]),
                clip=float(contract["clip"]),
                max_grad_norm=float(contract["max_grad_norm"]),
            )
            check()
            sync_cuda(a.device)
            after_ppo = (adam_steps(oa), adam_steps(oc))
            ppo_s = time.perf_counter() - ppo_start

            expected_steps = epochs * ((int(metrics["n_samples"]) + minibatch - 1) // minibatch)
            if (after_ppo[0] - before[0], after_ppo[1] - before[1]) != (expected_steps, expected_steps):
                raise ValueError("ordinary optimizer step accounting mismatch")
            if int(metrics["n_samples"]) != sum(ep.frames for ep in trajs):
                raise ValueError("sample/frame accounting mismatch")
            if state_dict_sha256(s.state_dict()) != frozen_s_sha:
                raise RuntimeError("frozen S mutated")

            ordinary_actor += after_ppo[0] - before[0]
            ordinary_critic += after_ppo[1] - before[1]

            pool.sync_weights(
                {k: v.detach().cpu() for k, v in p.state_dict().items()}, policy_version=u, stop_check=stopped
            )
            for key, value in (("rollout_s", rollout_s), ("batch_s", batch_s), ("ppo_s", ppo_s)):
                timing[key] = timing.get(key, 0.0) + value

            with (out / "updates.jsonl").open("a") as f:
                f.write(
                    json.dumps(
                        {
                            "update": u,
                            "frames": sum(ep.frames for ep in trajs),
                            "wall_s": time.perf_counter() - start,
                            "seeds": seeds,
                            "episodes": [dict(**ep.summary(), cap_frames=cap) for ep in trajs],
                            "attempted_episodes": len(seeds),
                            "completed_episodes": len(trajs),
                            "epochs": epochs,
                            "minibatch": minibatch,
                            "expected_ordinary_steps": expected_steps,
                            "timings": {"rollout_s": rollout_s, "batch_s": batch_s, "ppo_s": ppo_s},
                            "ordinary_actor_delta": after_ppo[0] - before[0],
                            "ordinary_critic_delta": after_ppo[1] - before[1],
                            "ordinary_actor_cumulative": ordinary_actor,
                            "ordinary_critic_cumulative": ordinary_critic,
                            "actor_total": after_ppo[0],
                            "critic_total": after_ppo[1],
                            "metrics": metrics,
                        },
                        allow_nan=False,
                    )
                    + "\n"
                )
            completed = u
            if u in boundaries:
                boundary(u)
            status("running")

        check()
        cleanup_start = time.perf_counter()
        stats = pool.shutdown_and_stats()
        json_write(out / "workers.json", stats)
        pool = None
        check()
        timing["cleanup_s"] = time.perf_counter() - cleanup_start
        timing["total_s"] = time.perf_counter() - total_start
        timing["parent_cpu_s"] = time.process_time() - cpu_start
        json_write(out / "timing.json", timing)

        if source_digest() != digest:
            raise RuntimeError("production source changed during run")
        if file_hash(a.control_pins) != semantic["control_pins_sha"]:
            raise ValueError("control pin file changed")
        if consume_control(a.control_dir, a.control_pins, stopped) != pins:
            raise ValueError("control changed")
        if best is None or best not in rl_boundaries:
            raise ValueError("RL-only best_update missing")
        check()

        json_write(
            out / "closed.json",
            {
                "formal": not a.smoke,
                "completed_updates": completed,
                "latest_validated_update": latest,
                "workers_stats": {"path": "workers.json", "sha256": file_hash(out / "workers.json")},
                "worker_pids": [row["pid"] for row in stats],
                "best_update": best,
                "source_tree_sha": digest,
                "manifest_sha": file_hash(out / "manifest.json"),
                "checkpoint_states": checkpoint_states,
                "checkpoint_hashes": {ckpt_name(u): file_hash(out / ckpt_name(u)) for u in boundaries},
            },
        )
        status("complete")
    except BaseException as exc:
        errors.append(repr(exc))
        raise
    finally:
        for cleanup in (
            lambda: pool.close() if pool is not None else None,
            lambda: torch.set_num_threads(original_threads),
            lambda: os.sched_setaffinity(0, original_affinity),
        ):
            try:
                cleanup()
            except BaseException as exc:
                errors.append("cleanup: " + repr(exc))
        if errors or stop:
            status("stopped" if stop else "failed")
        for sig, h in handlers.items():
            signal.signal(sig, h)
        if (errors or stop) and not sys.exc_info()[0]:
            raise RuntimeError(str(errors or stop))
    return 0


def main(argv=None, role: str = "Pv46") -> int:
    a = parser().parse_args(argv)
    with runtime(search=False):
        return execute(a, role)


if __name__ == "__main__":
    raise SystemExit(main())
