"""Pv45 orchestration: warm-start Pv37 BEST actor, iterative critic warmup, short-horizon KL-PPO."""
import argparse
import json
import math
import os
import random
import shutil
import signal
import time
from pathlib import Path

import numpy as np
import torch

from qrokkun_ai.v21.agents.player_v21 import state_dict_sha256
from qrokkun_ai.v24.core import file_hash
from qrokkun_ai.v31 import core
from qrokkun_ai.v35.initialization import locked_spawner
from qrokkun_ai.v37.run import ckpt_name, json_write, sync_cuda
from . import learner
from .adapter import EpisodePool, runtime, validate_worker_coverage
from .fingerprint import source_digest
from .protocol import (
    archive_source,
    consume_control,
    read_pinned_json,
    rl_training_seeds,
    warmup_seeds,
)
from .reference import (
    actor_state_sha,
    build_warmstart_student,
    critic_state_sha,
    load_reference_policy,
    verify_reference_policy,
)
from .roles import arm_contract


def arm_hyperparameters(role: str) -> dict:
    if role not in ("Pv45",):
        raise ValueError("fixed arm role")
    c = arm_contract(role)
    return {
        "ppo": float(c["ppo_weight"]),
        "kl_ref": float(c["kl_coef"]),
        "entropy": float(c["entropy_coef"]),
        "dagger": float(c["dagger_weight"]),
        "gamma": float(c["gamma"]),
        "lam": float(c["lam"]),
        "death_penalty": float(c["death_penalty"]),
        "distance_shaping_coef": float(c["distance_shaping_coef"]),
        "reward_scale": float(c["reward_scale"]),
        "actor_lr": float(c["actor_lr"]),
        "critic_lr": float(c["critic_lr"]),
        "warmup_updates": int(c["warmup_updates"]),
        "epochs": int(core.v21.PPO_EPOCHS),
        "minibatch": int(core.v21.PPO_MINIBATCH),
        "clip": float(core.v21.PPO_CLIP),
        "max_grad_norm": float(core.v21.PPO_MAX_GRAD_NORM),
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
        "reference-checkpoint",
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


def expected_steps(n_samples: int) -> int:
    return core.v21.PPO_EPOCHS * ((int(n_samples) + core.v21.PPO_MINIBATCH - 1) // core.v21.PPO_MINIBATCH)


def execute(a, role: str = "Pv45") -> int:
    if role not in ("Pv45",):
        raise ValueError("fixed arm role")
    version = "pv45"
    scratch = validate_inputs(a)
    contract = arm_contract(role)

    total_start = time.perf_counter()
    cpu_start = time.process_time()
    timing: dict[str, float] = dict(checkpoint_s=0.0, validation_s=0.0, warmup_rollout_s=0.0, warmup_batch_s=0.0, warmup_opt_s=0.0)
    ordinary_actor = 0
    ordinary_critic = 0
    warmup_critic_steps = 0
    warmup_frames = 0

    if a.smoke:
        warmup_updates, updates, episodes, cap, workers, nval, cadence = (1, 2, 3, 180, 2, 2, 1)
    else:
        warmup_updates, updates, episodes, cap, workers, nval, cadence = (
            int(contract["warmup_updates"]),
            int(contract["updates"]),
            int(contract["episodes"]),
            int(contract["cap"]),
            int(contract["workers"]),
            16,
            10,
        )

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=False)
    stop: list = []
    errors: list[str] = []
    pool = None
    completed = 0
    completed_warmup = 0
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
            dict(
                status=state,
                completed_warmup=completed_warmup,
                target_warmup=warmup_updates,
                completed_updates=completed,
                target_updates=updates,
                errors=errors,
                owner_stop=stop,
            ),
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
        local_s = scratch / ("pv45-spawner-" + file_hash(a.spawner_checkpoint) + ".pt")
        if not local_s.exists():
            shutil.copyfile(a.spawner_checkpoint, local_s)
        if file_hash(local_s) != file_hash(a.spawner_checkpoint):
            raise ValueError("local S copy hash mismatch")
        s = locked_spawner(local_s)
        ref_policy = load_reference_policy(a.reference_checkpoint, scratch)
        p = build_warmstart_student(ref_policy)

        initial_actor_sha = actor_state_sha(p)
        initial_critic_sha = critic_state_sha(p)
        initial_full_sha = state_dict_sha256(p.state_dict())
        frozen_s_sha = state_dict_sha256(s.state_dict())

        random.seed(17)
        np.random.seed(17)
        torch.manual_seed(17)
        oa, oc = learner.optimizers(p)
        gen = torch.Generator(device="cpu").manual_seed(core.PERM_BASE + 17)
        boundaries = sorted({0, *range(cadence, updates + 1, cadence), updates})
        rl_boundaries = [u for u in boundaries if u > 0]

        semantic = dict(
            hyperparameters=arm_hyperparameters(role),
            inputs={
                "spawner": file_hash(a.spawner_checkpoint),
                "reference_policy": file_hash(a.reference_checkpoint),
            },
            architecture=p.architecture_metadata(),
            fresh_adam=True,
            critic_retained_after_warmup=True,
            schema=version + "_smoke_v1" if a.smoke else version + "_manifest_v1",
            teacher_enabled=False,
            reference_policy=ref_policy.identity,
            ppo_weight=float(contract["ppo_weight"]),
            ppo_weight_mode="fixed",
            kl_coef=float(contract["kl_coef"]),
            entropy_coef=float(contract["entropy_coef"]),
            dagger_weight=float(contract["dagger_weight"]),
            gamma=float(contract["gamma"]),
            lam=float(contract["lam"]),
            death_penalty=float(contract["death_penalty"]),
            reward_scale=float(contract["reward_scale"]),
            actor_lr=float(contract["actor_lr"]),
            critic_lr=float(contract["critic_lr"]),
            warmup_updates=warmup_updates,
            warmup_seed_base=80000,
            nonformal=bool(a.smoke),
            source_commit=a.source_commit,
            source_tree_sha=source_digest(),
            updates=updates,
            episodes=episodes,
            cap=cap,
            workers=workers,
            seed=17,
            hidden=472,
            validation=nval,
            P_offset=26000000,
            S_train_offset=25000000,
            S_validation_offset=24000000,
            permutation_seed=27000017,
            checkpoint_boundaries=boundaries,
            validation_boundaries=boundaries,
            best_selection_boundaries=rl_boundaries,
            initial_actor_state_sha=initial_actor_sha,
            initial_critic_state_sha=initial_critic_sha,
            initial_player_state_sha=initial_full_sha,
            spawner_state_sha=frozen_s_sha,
            control_pin=pins,
            control_pins_path=str(Path(a.control_pins).resolve()),
            control_pins_sha=file_hash(a.control_pins),
            difficulty_train=0,
            difficulty_validation=0,
            budget="warmstart Pv37 u160 + W20 critic warmup + U1000 E20 zero-entropy pure-hazard KL-PPO",
        )
        semantic["distance_shaping_coef"] = float(contract["distance_shaping_coef"])
        json_write(
            out / "manifest.json",
            dict(arm=role, semantic=semantic, source_archive_sha=file_hash(out / "source.tar")),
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
            needed = core.estimate_bytes(472, sum(v >= u for v in boundaries) + 1)
            if shutil.disk_usage(out).free < needed:
                raise OSError("checkpoint disk space guard")
            checkpoint_start = time.perf_counter()
            core.finite(p.state_dict())
            checkpoint_states[ckpt_name(u)] = state_dict_sha256(p.state_dict())
            torch.save(
                dict(
                    state_sha=checkpoint_states[ckpt_name(u)],
                    actor_state_sha=actor_state_sha(p),
                    critic_state_sha=critic_state_sha(p),
                    schema=version + "_checkpoint_v1",
                    arm=role,
                    update=u,
                    architecture=p.architecture_metadata(),
                    source_tree_sha=semantic["source_tree_sha"],
                    model={k: v.detach().cpu() for k, v in p.state_dict().items()},
                    actor=oa.state_dict(),
                    critic=oc.state_dict(),
                    training_rng=gen.get_state(),
                    rng_metadata=dict(
                        python=random.getstate(),
                        numpy=np.random.get_state(),
                        torch_cpu=torch.get_rng_state(),
                        torch_cuda=torch.cuda.get_rng_state_all()
                        if a.device.startswith("cuda") and torch.cuda.is_initialized()
                        else [],
                    ),
                ),
                out / ckpt_name(u),
            )
            timing["checkpoint_s"] += time.perf_counter() - checkpoint_start

            validation_start = time.perf_counter()
            rows = pool.collect(
                list(range(600000, 600000 + nval)), cap, validation=True, stop_check=stopped
            )
            if [ep.summary()["seed"] for ep in rows] != list(range(600000, 600000 + nval)):
                raise ValueError("exact validation coverage mismatch")
            total = sum(ep.frames for ep in rows)

            # Formal u0 gate: prove unmodified warm-start actor reproduces Pv37 BEST u160 exactly.
            if u == 0 and not a.smoke:
                old = read_pinned_json(a.control_dir, "evaluation-000160.json", pins, stopped)[
                    "episodes"
                ]
                observed = [dict(**ep.summary(), cap_frames=cap) for ep in rows]
                if len(old) != 16 or len(observed) != 16:
                    raise ValueError("exact normal u0 coverage")
                for candidate, control in zip(observed, old):
                    if any(candidate[k] != control[k] for k in ("seed", "frames", "death", "censored")):
                        raise ValueError("u0 warm-start actor differs from Pv37 BEST u160 before optimization")

            # PRIMARY BEST selects strictly over RL-updated boundaries (u > 0).
            if u > 0 and total > best_total:
                best, best_total = u, total

            timing["validation_s"] += time.perf_counter() - validation_start
            latest = u
            json_write(
                out / f"evaluation-{u:06d}.json",
                dict(
                    update=u,
                    total_frames=total,
                    episodes=[dict(**ep.summary(), cap_frames=cap) for ep in rows],
                ),
            )
            pointers = [("initial", 0), ("latest", u)]
            if best is not None:
                pointers.append(("best", best))
            if u == updates:
                pointers.append(("terminal", u))
            for label, v in pointers:
                json_write(out / (label + ".json"), dict(update=v, checkpoint=ckpt_name(v)))

        timing["startup_s"] = time.perf_counter() - startup_start
        pool.sync_weights(p.state_dict(), policy_version=0, stop_check=stopped)
        boundary(0)

        # Full u0 equivalence gate runs on CPU before CUDA startup.
        from .supervise import cuda_idle

        cuda_idle(a)
        check()
        core.configure_runtime(a.device)
        p = p.to(a.device)
        ref_policy.model = ref_policy.model.to(a.device)
        oa, oc = learner.optimizers(p)
        warmup_gen = torch.Generator(device=a.device).manual_seed(core.PERM_BASE + 17)
        random.seed(17)
        np.random.seed(17)
        torch.manual_seed(17)

        # Phase 1: Iterative frozen-actor critic warmup with per-update CPU pool sync.
        for w in range(1, warmup_updates + 1):
            check()
            w_start = time.perf_counter()
            w_seeds = warmup_seeds(w, episodes)
            json_write(
                out / "attempt.json",
                dict(phase="warmup", warmup_update=w, seeds=w_seeds, status="collecting"),
            )
            trajs = pool.collect(w_seeds, cap, validation=False, stop_check=stopped)
            if [ep.summary()["seed"] for ep in trajs] != w_seeds:
                raise ValueError("exact warmup episode coverage mismatch")
            w_rollout_s = time.perf_counter() - w_start

            b_start = time.perf_counter()
            batch = learner.assemble_batch(trajs, p, a.device)
            w_batch_s = time.perf_counter() - b_start

            before = (adam_steps(oa), adam_steps(oc))
            opt_start = time.perf_counter()
            w_metrics = learner.warmup_critic(
                p, oc, batch, generator=warmup_gen, stop_check=stopped
            )
            check()
            sync_cuda(a.device)
            w_opt_s = time.perf_counter() - opt_start
            after = (adam_steps(oa), adam_steps(oc))

            w_frames = sum(ep.frames for ep in trajs)
            exp_steps = expected_steps(w_frames)
            if w_metrics["n_samples"] != w_frames:
                raise ValueError("warmup sample/frame accounting mismatch")
            if after[0] != 0 or before[0] != 0:
                raise RuntimeError("actor optimizer stepped during critic warmup")
            if after[1] - before[1] != exp_steps:
                raise ValueError("warmup critic optimizer step accounting mismatch")
            cur_actor_sha = actor_state_sha(p)
            if cur_actor_sha != initial_actor_sha:
                raise RuntimeError("actor weights mutated during critic warmup")
            if state_dict_sha256(s.state_dict()) != frozen_s_sha:
                raise RuntimeError("frozen S mutated during warmup")

            warmup_critic_steps += after[1] - before[1]
            warmup_frames += w_frames
            # Sync updated critic to CPU workers before the next warmup rollout (and before RL u=1).
            pool.sync_weights(
                {k: v.detach().cpu() for k, v in p.state_dict().items()},
                policy_version=w,
                stop_check=stopped,
            )
            timing["warmup_rollout_s"] += w_rollout_s
            timing["warmup_batch_s"] += w_batch_s
            timing["warmup_opt_s"] += w_opt_s
            with (out / "warmup.jsonl").open("a") as f:
                f.write(
                    json.dumps(
                        dict(
                            warmup_update=w,
                            frames=w_frames,
                            wall_s=time.perf_counter() - w_start,
                            seeds=w_seeds,
                            episodes=[dict(**ep.summary(), cap_frames=cap) for ep in trajs],
                            attempted_episodes=len(w_seeds),
                            completed_episodes=len(trajs),
                            epochs=core.v21.PPO_EPOCHS,
                            minibatch=core.v21.PPO_MINIBATCH,
                            expected_critic_steps=exp_steps,
                            critic_delta=after[1] - before[1],
                            critic_cumulative=warmup_critic_steps,
                            actor_steps=after[0],
                            actor_state_sha=cur_actor_sha,
                            timings=dict(
                                rollout_s=w_rollout_s, batch_s=w_batch_s, warmup_s=w_opt_s
                            ),
                            metrics=w_metrics,
                        ),
                        allow_nan=False,
                    )
                    + "\n"
                )
            completed_warmup = w
            status("warming_up")

        # Post-warmup integrity gate & checkpoint.
        if actor_state_sha(p) != initial_actor_sha:
            raise RuntimeError("post-warmup actor state mismatch")
        if adam_steps(oa) != 0:
            raise RuntimeError("post-warmup actor optimizer non-zero")
        if adam_steps(oc) != warmup_critic_steps:
            raise RuntimeError("post-warmup critic step accounting mismatch")
        post_warmup_critic_sha = critic_state_sha(p)
        if post_warmup_critic_sha == initial_critic_sha:
            raise RuntimeError("critic weights did not change during warmup")
        core.finite(p.state_dict())
        warmup_ckpt_state_sha = state_dict_sha256(p.state_dict())
        torch.save(
            dict(
                state_sha=warmup_ckpt_state_sha,
                actor_state_sha=actor_state_sha(p),
                critic_state_sha=post_warmup_critic_sha,
                schema=version + "_warmup_checkpoint_v1",
                arm=role,
                warmup_updates=warmup_updates,
                warmup_critic_steps=warmup_critic_steps,
                architecture=p.architecture_metadata(),
                source_tree_sha=semantic["source_tree_sha"],
                model={k: v.detach().cpu() for k, v in p.state_dict().items()},
                actor=oa.state_dict(),
                critic=oc.state_dict(),
            ),
            out / "checkpoint-warmup.pt",
        )
        warmup_ckpt_sha = file_hash(out / "checkpoint-warmup.pt")

        # Reset RL training RNG streams cleanly before RL update 1.
        random.seed(17)
        np.random.seed(17)
        torch.manual_seed(17)
        gen = torch.Generator(device=a.device).manual_seed(core.PERM_BASE + 17)

        # Phase 2: Short-horizon KL-regularized PPO fine-tuning.
        for u in range(1, updates + 1):
            check()
            start = time.perf_counter()
            seeds = rl_training_seeds(u, episodes)
            json_write(
                out / "attempt.json",
                dict(
                    phase="rl",
                    update=u,
                    seeds=seeds,
                    attempted_episodes=len(seeds),
                    completed_episodes=None,
                    status="collecting",
                ),
            )
            trajs = pool.collect(seeds, cap, validation=False, stop_check=stopped)
            json_write(
                out / "attempt.json",
                dict(
                    phase="rl",
                    update=u,
                    seeds=seeds,
                    attempted_episodes=len(seeds),
                    completed_episodes=len(trajs),
                    status="collected",
                ),
            )
            if [ep.summary()["seed"] for ep in trajs] != seeds:
                raise ValueError("exact training episode coverage mismatch")
            rollout_s = time.perf_counter() - start

            batch_start = time.perf_counter()
            batch = learner.assemble_batch(trajs, p, a.device)
            batch_s = time.perf_counter() - batch_start

            before = (adam_steps(oa), adam_steps(oc))
            ppo_start = time.perf_counter()
            metrics = learner.train(
                p,
                ref_policy.model,
                oa,
                oc,
                batch,
                generator=gen,
                stop_check=stopped,
                ppo_weight=float(contract["ppo_weight"]),
                kl_coef=float(contract["kl_coef"]),
                entropy_coef=float(contract["entropy_coef"]),
            )
            check()
            sync_cuda(a.device)
            after_ppo = (adam_steps(oa), adam_steps(oc))
            ppo_s = time.perf_counter() - ppo_start

            frames = sum(ep.frames for ep in trajs)
            exp_steps = expected_steps(frames)
            if (after_ppo[0] - before[0], after_ppo[1] - before[1]) != (exp_steps, exp_steps):
                raise ValueError("ordinary optimizer step accounting mismatch")
            if metrics["n_samples"] != frames:
                raise ValueError("sample/frame accounting mismatch")
            ordinary_actor += after_ppo[0] - before[0]
            ordinary_critic += after_ppo[1] - before[1]
            if after_ppo[0] != ordinary_actor or after_ppo[1] != warmup_critic_steps + ordinary_critic:
                raise ValueError("cumulative optimizer step reconciliation mismatch")
            if state_dict_sha256(s.state_dict()) != frozen_s_sha:
                raise RuntimeError("frozen S mutated")

            pool.sync_weights(
                {k: v.detach().cpu() for k, v in p.state_dict().items()},
                policy_version=warmup_updates + u,
                stop_check=stopped,
            )
            for key, value in dict(rollout_s=rollout_s, batch_s=batch_s, ppo_s=ppo_s).items():
                timing[key] = timing.get(key, 0.0) + value

            with (out / "updates.jsonl").open("a") as f:
                f.write(
                    json.dumps(
                        dict(
                            update=u,
                            frames=frames,
                            wall_s=time.perf_counter() - start,
                            seeds=seeds,
                            episodes=[dict(**ep.summary(), cap_frames=cap) for ep in trajs],
                            attempted_episodes=len(seeds),
                            completed_episodes=len(trajs),
                            epochs=core.v21.PPO_EPOCHS,
                            minibatch=core.v21.PPO_MINIBATCH,
                            expected_ordinary_steps=exp_steps,
                            timings=dict(rollout_s=rollout_s, batch_s=batch_s, ppo_s=ppo_s),
                            ordinary_actor_delta=after_ppo[0] - before[0],
                            ordinary_critic_delta=after_ppo[1] - before[1],
                            ordinary_actor_cumulative=ordinary_actor,
                            ordinary_critic_cumulative=ordinary_critic,
                            actor_total=after_ppo[0],
                            critic_total=after_ppo[1],
                            metrics=metrics,
                        ),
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
        if any(row.get("source_tree_sha") != semantic["source_tree_sha"] for row in stats):
            raise ValueError("worker source closure mismatch")
        validate_worker_coverage(stats, workers, [row["pid"] for row in stats])
        if any(
            row["frozen_S_verified"] is not True
            or row["cuda_initialized"] is not False
            or row["tasks"] <= 0
            for row in stats
        ):
            raise ValueError("unclean training workers")
        if state_dict_sha256(s.state_dict()) != frozen_s_sha:
            raise ValueError("frozen S changed at closure")

        timing["cleanup_s"] = time.perf_counter() - cleanup_start
        timing["total_s"] = time.perf_counter() - total_start
        timing["parent_cpu_s"] = time.process_time() - cpu_start
        json_write(out / "timing.json", timing)

        verify_reference_policy(ref_policy)
        if source_digest() != semantic["source_tree_sha"]:
            raise RuntimeError("production source changed")
        if file_hash(a.control_pins) != semantic["control_pins_sha"]:
            raise ValueError("control pin file changed")
        if consume_control(a.control_dir, a.control_pins, stopped) != pins:
            raise ValueError("control changed")
        if best is None:
            raise RuntimeError("no RL best update selected")
        check()

        json_write(
            out / "closed.json",
            dict(
                formal=not a.smoke,
                completed_warmup=completed_warmup,
                warmup_frames=warmup_frames,
                warmup_critic_steps=warmup_critic_steps,
                warmup_checkpoint_sha=warmup_ckpt_sha,
                warmup_checkpoint_state_sha=warmup_ckpt_state_sha,
                completed_updates=completed,
                latest_validated_update=latest,
                reference_policy=ref_policy.identity,
                ref_frozen_verified=True,
                workers_stats=dict(path="workers.json", sha256=file_hash(out / "workers.json")),
                worker_pids=[row["pid"] for row in stats],
                best_update=best,
                source_tree_sha=semantic["source_tree_sha"],
                manifest_sha=file_hash(out / "manifest.json"),
                checkpoint_states=checkpoint_states,
                checkpoint_hashes={ckpt_name(u): file_hash(out / ckpt_name(u)) for u in boundaries},
            ),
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
        if (errors or stop) and not __import__("sys").exc_info()[0]:
            raise RuntimeError(str(errors or stop))
    return 0


def main(argv=None, role: str = "Pv45") -> int:
    a = parser().parse_args(argv)
    with runtime(search=False):
        return execute(a, role)


if __name__ == "__main__":
    raise SystemExit(main())
