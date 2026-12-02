"""Pv46 formal closure validation and once-only final64 paired evaluation against preserved Pv37."""
from __future__ import annotations

import json
import math
import shutil
import signal
import sys
import tarfile
import time
from pathlib import Path

import torch

from qrokkun_ai.v21.agents.player_v21 import state_dict_sha256
from qrokkun_ai.v24.core import file_hash
from qrokkun_ai.v25.run import claim
from qrokkun_ai.v31 import core
from qrokkun_ai.v37.run import ckpt_name, json_write

from .adapter import EpisodePool, runtime, validate_worker_coverage
from .fingerprint import ROOT, source_digest, source_files
from .initialization import locked_spawner, random_player_v46
from .model import PlayerV46
from .protocol import (
    FINAL_SEEDS,
    RL_SCHEDULE,
    SCHEDULE,
    consume_control,
    paired,
    read,
    read_pinned_json,
    training_seeds,
    validate_record,
)
from .roles import arm_contract

SEMANTIC_KEYS = (
    "updates",
    "episodes",
    "cap",
    "workers",
    "seed",
    "observation_mode",
    "architecture_spec",
    "teacher_spec",
    "dagger_weight",
    "hard_ratio",
    "soft_ratio",
    "critical_weight",
    "ppo_weight",
    "entropy_coef",
    "gamma",
    "lam",
    "death_penalty",
    "distance_shaping_coef",
    "reward_scale",
    "actor_lr",
    "critic_lr",
    "epochs",
    "minibatch",
    "clip",
    "max_grad_norm",
    "rng_offsets",
    "initial_player_state_sha",
    "spawner_file_sha",
    "spawner_state_sha",
)


def closure(out, stop=lambda: False) -> tuple[dict, dict]:
    out = Path(out)
    m, c, t = [read(out, n) for n in ("manifest.json", "closed.json", "status.json")]
    s = m["semantic"]
    from .run import arm_hyperparameters

    if m["arm"] != "Pv46":
        raise ValueError(f"fixed arm identity mismatch: {m['arm']!r}")
    contract = arm_contract("Pv46")
    for key in SEMANTIC_KEYS:
        if s.get(key) != contract[key]:
            raise ValueError(f"fixed arm semantic mismatch: {key}")
    if s.get("hyperparameters") != arm_hyperparameters("Pv46"):
        raise ValueError("hyperparameters mismatch")

    digest = source_digest()
    if m["source_archive_sha"] != file_hash(out / "source.tar"):
        raise ValueError("source archive hash mismatch")
    expected_archive_names = {str(p.relative_to(ROOT)) for p in source_files()}
    with tarfile.open(out / "source.tar") as archive:
        if set(archive.getnames()) != expected_archive_names:
            raise ValueError("source archive membership mismatch")

    if (
        s.get("schema") != "pv46_manifest_v1"
        or s.get("nonformal")
        or not c.get("formal")
        or c.get("completed_updates") != 1000
        or c.get("latest_validated_update") != 1000
        or t.get("status") != "complete"
        or t.get("errors")
        or t.get("owner_stop")
        or c.get("manifest_sha") != file_hash(out / "manifest.json")
        or s.get("source_tree_sha") != digest
        or c.get("source_tree_sha") != digest
        or s.get("checkpoint_boundaries") != SCHEDULE
        or s.get("validation_boundaries") != SCHEDULE
        or s.get("best_selection_boundaries") != RL_SCHEDULE
    ):
        raise ValueError("complete clean formal Pv46 closure required")

    if c["workers_stats"] != {"path": "workers.json", "sha256": file_hash(out / "workers.json")}:
        raise ValueError("training worker stats hash mismatch")
    workers = read(out, "workers.json")
    validate_worker_coverage(workers, int(s["workers"]), c["worker_pids"])
    for worker in workers:
        if (
            worker.get("frozen_S_verified") is not True
            or worker.get("cuda_initialized") is not False
            or worker.get("source_tree_sha") != digest
            or int(worker.get("tasks", 0)) <= 0
            or any(not math.isfinite(worker[k]) or worker[k] < 0 for k in ("cpu_s", "wall_s"))
        ):
            raise ValueError("unclean training worker stats")

    expected_ckpts = {ckpt_name(u) for u in SCHEDULE}
    if set(c["checkpoint_states"]) != expected_ckpts:
        raise ValueError("checkpoint state coverage mismatch")
    if set(c["checkpoint_hashes"]) != expected_ckpts:
        raise ValueError("checkpoint hash coverage mismatch")

    rl_totals: list[tuple[int, int]] = []
    for u in SCHEDULE:
        if stop():
            raise InterruptedError("owner stop")
        if file_hash(out / ckpt_name(u)) != c["checkpoint_hashes"][ckpt_name(u)]:
            raise ValueError(f"checkpoint bytes mismatch: {ckpt_name(u)}")
        e = read(out, f"evaluation-{u:06d}.json")
        if [r["seed"] for r in e["episodes"]] != list(range(600000, 600016)):
            raise ValueError(f"validation seeds mismatch at u={u}")
        for r in e["episodes"]:
            validate_record(r)
        total = sum(r["frames"] for r in e["episodes"])
        if total != e["total_frames"]:
            raise ValueError(f"validation total mismatch at u={u}")
        if u > 0:
            rl_totals.append((u, total))

    if c["best_update"] not in RL_SCHEDULE:
        raise ValueError("best_update must be in RL_SCHEDULE (u=0 excluded)")
    if max(rl_totals, key=lambda x: x[1])[0] != c["best_update"]:
        raise ValueError("earliest RL best_update mismatch")

    for label, u in (
        ("initial", 0),
        ("best", c["best_update"]),
        ("latest", 1000),
        ("terminal", 1000),
    ):
        if read(out, f"{label}.json") != {"update": u, "checkpoint": ckpt_name(u)}:
            raise ValueError(f"checkpoint role pointer mismatch: {label}")

    if stop():
        raise InterruptedError("owner stop")
    updates = [json.loads(line) for line in (out / "updates.jsonl").read_text().splitlines() if line.strip()]
    if [row["update"] for row in updates] != list(range(1, 1001)):
        raise ValueError("update coverage mismatch")
    a_cum = c_cum = 0
    epochs = int(contract["epochs"])
    minibatch = int(contract["minibatch"])
    for row in updates:
        seeds = training_seeds(row["update"], int(contract["episodes"]))
        expected_steps = epochs * ((row["frames"] + minibatch - 1) // minibatch)
        a_cum += expected_steps
        c_cum += expected_steps
        if (
            row["seeds"] != seeds
            or [ep["seed"] for ep in row["episodes"]] != seeds
            or row["attempted_episodes"] != 20
            or row["completed_episodes"] != 20
            or row["frames"] != sum(ep["frames"] for ep in row["episodes"])
            or row["metrics"]["n_samples"] != row["frames"]
            or row["expected_ordinary_steps"] != expected_steps
            or row["ordinary_actor_delta"] != expected_steps
            or row["ordinary_critic_delta"] != expected_steps
            or row["ordinary_actor_cumulative"] != a_cum
            or row["ordinary_critic_cumulative"] != c_cum
            or row["actor_total"] != a_cum
            or row["critic_total"] != c_cum
        ):
            raise ValueError(f"update accounting mismatch at u={row['update']}")
        for ep in row["episodes"]:
            validate_record(ep)
    return m, c


def execute(a, role: str = "Pv46") -> int:
    from .run import validate_inputs

    scratch = validate_inputs(a)
    out = Path(a.out_dir)
    errors: list[str] = []
    stopped: list = []
    handlers: dict = {}
    pool = None
    owned = False

    def stop(sig, *_) -> None:
        stopped.append(sig)
        if pool is not None:
            pool.stop_event.set()

    def cancelled() -> bool:
        if time.time() >= a.deadline_epoch and "deadline" not in stopped:
            stopped.append("deadline")
        if Path(a.stop_path).exists() and "owner STOP" not in stopped:
            stopped.append("owner STOP")
        if stopped and pool is not None:
            pool.stop_event.set()
        return bool(stopped)

    def check() -> None:
        if cancelled():
            raise InterruptedError("owner stop")

    try:
        for sig in (signal.SIGINT, signal.SIGTERM):
            handlers[sig] = signal.signal(sig, stop)
        m, c = closure(out, cancelled)
        if m["arm"] != role:
            raise ValueError("arm identity mismatch")
        if m["semantic"]["source_commit"] != a.source_commit:
            raise ValueError("source commit mismatch")
        if m["semantic"].get("control_pins_sha", file_hash(a.control_pins)) != file_hash(a.control_pins):
            raise ValueError("control pin file changed")
        if consume_control(a.control_dir, a.control_pins, cancelled) != m["semantic"]["control_pin"]:
            raise ValueError("control changed")
        old = read_pinned_json(a.control_dir, "final.json", m["semantic"]["control_pin"], cancelled)["results"]
        check()
        claim(out / "final-claimed.json", {"source_commit": a.source_commit})
        owned = True

        core.configure_runtime("cpu")
        arch_spec = m["semantic"]["architecture_spec"]
        p_template = random_player_v46(
            seed=int(m["semantic"]["seed"]),
            hidden=int(arch_spec["hidden"]),
            bullet_embed_dim=int(arch_spec["bullet_embed_dim"]),
            attn_heads=int(arch_spec["attn_heads"]),
            action_hidden=int(arch_spec["action_hidden"]),
        )
        local_s = scratch / f"pv46-spawner-{file_hash(a.spawner_checkpoint)}.pt"
        shutil.copyfile(a.spawner_checkpoint, local_s)
        if file_hash(local_s) != m["semantic"]["inputs"]["spawner"]:
            raise ValueError("local S copy hash mismatch")
        s = locked_spawner(local_s)
        if file_hash(a.spawner_checkpoint) != m["semantic"]["inputs"]["spawner"]:
            raise ValueError("S input changed")

        pool = EpisodePool(
            p_template=p_template,
            s_cpu=s,
            max_slots=16,
            max_cap=7200,
            workers=10,
            pin_cores="on",
            search=False,
            root=out / "final-cache",
            stats_path=out / "final-workers.json",
            stop_check=cancelled,
        )
        results: dict[str, dict] = {}
        for version, (label, u) in enumerate([("best", c["best_update"]), ("terminal", 1000)]):
            check()
            if label == "terminal" and u == c["best_update"]:
                results[label] = {"reference": "best", **results["best"]}
            else:
                local = scratch / f"pv46-final-{c['checkpoint_hashes'][ckpt_name(u)]}.pt"
                shutil.copyfile(out / ckpt_name(u), local)
                if file_hash(local) != c["checkpoint_hashes"][ckpt_name(u)]:
                    raise ValueError("local candidate checkpoint hash mismatch")
                check()
                payload = torch.load(local, map_location="cpu", weights_only=False)
                if (
                    payload["schema"] != "pv46_checkpoint_v1"
                    or payload["update"] != u
                    or payload["source_tree_sha"] != source_digest()
                ):
                    raise ValueError("checkpoint identity mismatch")
                net = PlayerV46.from_metadata(payload["architecture"])
                net.load_state_dict(payload["model"], strict=True)
                sha = state_dict_sha256(net.state_dict())
                if (
                    payload["arm"] != role
                    or sha != payload["state_sha"]
                    or sha != c["checkpoint_states"][ckpt_name(u)]
                ):
                    raise ValueError("checkpoint state identity mismatch")
                pool.sync_weights(net.state_dict(), policy_version=version, stop_check=cancelled)
                rows = []
                for start in range(0, 64, 16):
                    check()
                    trajs = pool.collect(FINAL_SEEDS[start : start + 16], 7200, validation=True, stop_check=cancelled)
                    rows.extend(dict(**ep.summary(), cap_frames=7200, state_sha=sha) for ep in trajs)
                for row in rows:
                    validate_record(row)
                if [r["seed"] for r in rows] != FINAL_SEEDS:
                    raise ValueError("final64 coverage mismatch")
                results[label] = {
                    "update": u,
                    "state_sha": sha,
                    "file_sha": file_hash(out / ckpt_name(u)),
                    "episodes": rows,
                    "player_mode": "argmax",
                    "spawner_mode": "stochastic",
                    "mean_seconds": sum(r["frames"] for r in rows) / 3840.0,
                }
            json_write(out / f"final-{label}.json", results[label])
            if read(out, f"final-{label}.json") != results[label]:
                raise ValueError("final readback mismatch")

        pool.shutdown_and_stats()
        pool = None
        check()
        closure(out, cancelled)
        check()
        if file_hash(a.control_pins) != m["semantic"].get("control_pins_sha", file_hash(a.control_pins)):
            raise ValueError("control pin file changed")
        if consume_control(a.control_dir, a.control_pins, cancelled) != m["semantic"]["control_pin"]:
            raise ValueError("control changed")
        check()
        json_write(
            out / "final.json",
            {
                "status": "complete",
                "results": results,
                "spawner_offset": 24000000,
                "primary": paired(results["best"]["episodes"], old["best"]["episodes"]),
                "secondary": paired(results["terminal"]["episodes"], old["terminal"]["episodes"]),
                "window": "previously seen reference; descriptive Branch-B joint architecture+teacher comparison vs preserved Pv37",
            },
        )
    except BaseException as exc:
        errors.append(repr(exc))
        raise
    finally:
        if pool is not None:
            try:
                pool.close()
            except BaseException as exc:
                errors.append("cleanup: " + repr(exc))
        if owned:
            json_write(
                out / "final-status.json",
                {
                    "status": "stopped" if stopped else "failed" if errors else "complete",
                    "errors": errors,
                    "owner_stop": stopped,
                },
            )
        for sig, h in handlers.items():
            signal.signal(sig, h)
        if (errors or stopped) and not sys.exc_info()[0]:
            raise RuntimeError(str(errors or stopped))
    return 0


def main(argv=None, role: str = "Pv46") -> int:
    from .run import parser

    a = parser().parse_args(argv)
    if a.smoke:
        raise ValueError("smoke has no formal final")
    with runtime():
        return execute(a, role)


if __name__ == "__main__":
    raise SystemExit(main())
