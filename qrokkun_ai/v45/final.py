"""Once-only normal-clock paired final evaluation after Pv45 warmup + RL closure."""
import json
import math
import shutil
import signal
import sys
import time
from pathlib import Path

import torch

from qrokkun_ai.v21.agents.player_v21 import state_dict_sha256
from qrokkun_ai.v24.core import file_hash
from qrokkun_ai.v25.run import claim
from qrokkun_ai.v31 import core
from qrokkun_ai.v35.initialization import locked_spawner, random_player
from qrokkun_ai.v35.model import PlayerV35
from qrokkun_ai.v37.run import ckpt_name, json_write
from .adapter import EpisodePool, runtime, validate_worker_coverage
from .fingerprint import source_digest
from .protocol import (
    FINAL_SEEDS,
    RL_SCHEDULE,
    SCHEDULE,
    consume_control,
    paired,
    read,
    read_pinned_json,
    rl_training_seeds,
    validate_record,
    warmup_seeds,
)
from .reference import validate_identity, verify_input
from .roles import arm_contract
from .run import arm_hyperparameters, expected_steps, parser, validate_inputs


def closure(out, stop=lambda: False):
    out = Path(out)
    m, c, t = [read(out, n) for n in ("manifest.json", "closed.json", "status.json")]
    s = m["semantic"]
    if m["arm"] not in ("Pv45",):
        raise ValueError("fixed arm identity")
    contract = arm_contract(m["arm"])
    validate_identity(s["reference_policy"])
    if c.get("reference_policy") != s["reference_policy"] or c.get("ref_frozen_verified") is not True:
        raise ValueError("reference policy closure mismatch")

    for key in (
        "updates",
        "warmup_updates",
        "episodes",
        "cap",
        "hidden",
        "workers",
        "seed",
        "teacher_enabled",
        "ppo_weight",
        "ppo_weight_mode",
        "kl_coef",
        "entropy_coef",
        "dagger_weight",
        "gamma",
        "lam",
        "death_penalty",
        "distance_shaping_coef",
        "reward_scale",
        "actor_lr",
        "critic_lr",
        "initial_actor_state_sha",
        "initial_critic_state_sha",
        "initial_player_state_sha",
    ):
        if s.get(key) != contract[key]:
            raise ValueError("fixed arm semantic mismatch: " + key)

    if s["hyperparameters"] != arm_hyperparameters("Pv45"):
        raise ValueError("hyperparameters mismatch")
    if m["source_archive_sha"] != file_hash(out / "source.tar"):
        raise ValueError("source archive changed")
    if (
        s["schema"] != "pv45_manifest_v1"
        or s["nonformal"]
        or not c["formal"]
        or c["completed_warmup"] != int(contract["warmup_updates"])
        or c["completed_updates"] != 1000
        or c["latest_validated_update"] != 1000
        or t["status"] != "complete"
        or t["errors"]
        or t["owner_stop"]
        or c["manifest_sha"] != file_hash(out / "manifest.json")
        or s["source_tree_sha"] != source_digest()
        or c["source_tree_sha"] != source_digest()
        or s["checkpoint_boundaries"] != SCHEDULE
        or s["validation_boundaries"] != SCHEDULE
        or s["best_selection_boundaries"] != RL_SCHEDULE
    ):
        raise ValueError("complete clean Pv45 formal closure required")

    if c["workers_stats"] != {"path": "workers.json", "sha256": file_hash(out / "workers.json")}:
        raise ValueError("training worker stats changed")
    workers = read(out, "workers.json")
    validate_worker_coverage(workers, s["workers"], c["worker_pids"])
    for worker in workers:
        if (
            worker.get("source_tree_sha") != s["source_tree_sha"]
            or worker["frozen_S_verified"] is not True
            or worker["cuda_initialized"] is not False
            or worker["tasks"] <= 0
            or any(not math.isfinite(worker[k]) or worker[k] < 0 for k in ("cpu_s", "wall_s"))
        ):
            raise ValueError("unclean training worker stats")

    # Verify warmup checkpoint & warmup.jsonl coverage and actor immutability.
    warmup_ckpt = out / "checkpoint-warmup.pt"
    if not warmup_ckpt.is_file() or file_hash(warmup_ckpt) != c["warmup_checkpoint_sha"]:
        raise ValueError("warmup checkpoint missing or hash mismatch")
    warmup_rows = [json.loads(line) for line in (out / "warmup.jsonl").read_text().splitlines() if line.strip()]
    expected_w = int(contract["warmup_updates"])
    if [r["warmup_update"] for r in warmup_rows] != list(range(1, expected_w + 1)):
        raise ValueError("warmup update coverage mismatch")
    w_frames_sum = 0
    w_steps_sum = 0
    for row in warmup_rows:
        if stop():
            raise InterruptedError("owner stop")
        seeds = warmup_seeds(row["warmup_update"], 20)
        exp_steps = expected_steps(row["frames"])
        w_frames_sum += row["frames"]
        w_steps_sum += row["critic_delta"]
        if (
            row["seeds"] != seeds
            or [ep["seed"] for ep in row["episodes"]] != seeds
            or row["attempted_episodes"] != 20
            or row["completed_episodes"] != 20
            or row["frames"] != sum(ep["frames"] for ep in row["episodes"])
            or row["metrics"]["n_samples"] != row["frames"]
            or row["actor_steps"] != 0
            or row["actor_state_sha"] != contract["initial_actor_state_sha"]
            or row["expected_critic_steps"] != exp_steps
            or row["critic_delta"] != exp_steps
            or row["critic_cumulative"] != w_steps_sum
        ):
            raise ValueError("warmup accounting or actor-immutability mismatch")
        for ep in row["episodes"]:
            validate_record(ep)
    if w_frames_sum != c["warmup_frames"] or w_steps_sum != c["warmup_critic_steps"]:
        raise ValueError("warmup totals mismatch with closed.json")

    # Verify checkpoints, evaluations, and RL-only BEST selection (excluding u=0).
    expected_ckpts = {ckpt_name(u) for u in SCHEDULE}
    if set(c["checkpoint_states"]) != expected_ckpts or set(c["checkpoint_hashes"]) != expected_ckpts:
        raise ValueError("checkpoint coverage mismatch")
    rl_totals: list[tuple[int, int]] = []
    for u in SCHEDULE:
        if stop():
            raise InterruptedError("owner stop")
        if file_hash(out / ckpt_name(u)) != c["checkpoint_hashes"][ckpt_name(u)]:
            raise ValueError("checkpoint bytes mismatch: " + ckpt_name(u))
        e = read(out, f"evaluation-{u:06d}.json")
        if [r["seed"] for r in e["episodes"]] != list(range(600000, 600016)):
            raise ValueError("validation seeds mismatch")
        for r in e["episodes"]:
            validate_record(r)
        total = sum(r["frames"] for r in e["episodes"])
        if total != e["total_frames"]:
            raise ValueError("validation total mismatch")
        if u > 0:
            rl_totals.append((u, total))

    if c["best_update"] not in RL_SCHEDULE:
        raise ValueError("best_update must be strictly in RL_SCHEDULE (excluding u=0)")
    if max(rl_totals, key=lambda x: x[1])[0] != c["best_update"]:
        raise ValueError("earliest RL-only best mismatch")
    for label, u in [("initial", 0), ("best", c["best_update"]), ("latest", 1000), ("terminal", 1000)]:
        if read(out, label + ".json") != {"update": u, "checkpoint": ckpt_name(u)}:
            raise ValueError("checkpoint role pointer mismatch: " + label)

    # Verify RL updates.jsonl and retained critic optimizer step reconciliation.
    if stop():
        raise InterruptedError("owner stop")
    updates_rows = [json.loads(line) for line in (out / "updates.jsonl").read_text().splitlines() if line.strip()]
    if [row["update"] for row in updates_rows] != list(range(1, 1001)):
        raise ValueError("RL update coverage mismatch")
    rl_actor_cum = 0
    rl_critic_cum = 0
    for row in updates_rows:
        seeds = rl_training_seeds(row["update"], 20)
        exp_steps = expected_steps(row["frames"])
        rl_actor_cum += row["ordinary_actor_delta"]
        rl_critic_cum += row["ordinary_critic_delta"]
        if (
            row["seeds"] != seeds
            or [ep["seed"] for ep in row["episodes"]] != seeds
            or row["attempted_episodes"] != 20
            or row["completed_episodes"] != 20
            or row["frames"] != sum(ep["frames"] for ep in row["episodes"])
            or row["metrics"]["n_samples"] != row["frames"]
            or row["ordinary_actor_delta"] != exp_steps
            or row["ordinary_critic_delta"] != exp_steps
            or row["expected_ordinary_steps"] != exp_steps
            or row["ordinary_actor_cumulative"] != rl_actor_cum
            or row["ordinary_critic_cumulative"] != rl_critic_cum
            or row["actor_total"] != rl_actor_cum
            or row["critic_total"] != w_steps_sum + rl_critic_cum
            or row["epochs"] != 4
            or row["minibatch"] != 512
        ):
            raise ValueError("RL update or retained critic optimizer accounting mismatch")
        for ep in row["episodes"]:
            validate_record(ep)
    return m, c


def execute(a, role: str = "Pv45") -> int:
    scratch = validate_inputs(a)
    verify_input(a.reference_checkpoint)
    out = Path(a.out_dir)
    errors: list[str] = []
    stopped: list = []
    handlers: dict = {}
    pool = None
    owned = False

    def stop(sig, *_):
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
        claim(out / "final-claimed.json", dict(source_commit=a.source_commit))
        owned = True

        core.configure_runtime("cpu")
        p = random_player()
        local_s = scratch / ("pv45-final-spawner-" + file_hash(a.spawner_checkpoint) + ".pt")
        shutil.copyfile(a.spawner_checkpoint, local_s)
        if file_hash(local_s) != m["semantic"]["inputs"]["spawner"]:
            raise ValueError("local S copy hash mismatch")
        s = locked_spawner(local_s)
        if file_hash(a.spawner_checkpoint) != m["semantic"]["inputs"]["spawner"]:
            raise ValueError("S input changed")

        pool = EpisodePool(
            p_template=p,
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
        results = {}
        for version, (label, u) in enumerate([("best", c["best_update"]), ("terminal", 1000)]):
            check()
            if label == "terminal" and u == c["best_update"]:
                results[label] = dict(reference="best", **results["best"])
            else:
                local = scratch / ("pv45-final-" + c["checkpoint_hashes"][ckpt_name(u)] + ".pt")
                shutil.copyfile(out / ckpt_name(u), local)
                if file_hash(local) != c["checkpoint_hashes"][ckpt_name(u)]:
                    raise ValueError("local candidate hash mismatch")
                check()
                payload = torch.load(local, map_location="cpu", weights_only=False)
                if (
                    payload["schema"] != "pv45_checkpoint_v1"
                    or payload["update"] != u
                    or payload["source_tree_sha"] != source_digest()
                ):
                    raise ValueError("checkpoint identity mismatch")
                net = PlayerV35.from_metadata(payload["architecture"])
                net.load_state_dict(payload["model"], strict=True)
                core.finite(net.state_dict())
                sha = state_dict_sha256(net.state_dict())
                if payload["arm"] != role or sha != payload["state_sha"] or sha != c["checkpoint_states"][ckpt_name(u)]:
                    raise ValueError("checkpoint state identity mismatch")
                pool.sync_weights(net.state_dict(), policy_version=version, stop_check=cancelled)
                rows = []
                for start in range(0, 64, 16):
                    check()
                    trajs = pool.collect(
                        FINAL_SEEDS[start : start + 16], 7200, validation=True, stop_check=cancelled
                    )
                    rows.extend(dict(**ep.summary(), cap_frames=7200, state_sha=sha) for ep in trajs)
                for row in rows:
                    validate_record(row)
                if [r["seed"] for r in rows] != FINAL_SEEDS:
                    raise ValueError("final coverage mismatch")
                results[label] = dict(
                    update=u,
                    state_sha=sha,
                    file_sha=file_hash(out / ckpt_name(u)),
                    episodes=rows,
                    player_mode="argmax",
                    spawner_mode="stochastic",
                    mean_seconds=sum(r["frames"] for r in rows) / 3840.0,
                )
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
        verify_input(a.reference_checkpoint)
        check()
        json_write(
            out / "final.json",
            dict(
                status="complete",
                results=results,
                spawner_offset=24000000,
                primary=paired(results["best"]["episodes"], old["best"]["episodes"]),
                secondary=paired(results["terminal"]["episodes"], old["terminal"]["episodes"]),
                window="previously seen reference; descriptive paired comparison against saved Pv37",
            ),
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
                dict(
                    status="stopped" if stopped else "failed" if errors else "complete",
                    errors=errors,
                    owner_stop=stopped,
                ),
            )
        for sig, h in handlers.items():
            signal.signal(sig, h)
        if (errors or stopped) and not sys.exc_info()[0]:
            raise RuntimeError(str(errors or stopped))
    return 0


def main(argv=None, role: str = "Pv45") -> int:
    a = parser().parse_args(argv)
    if a.smoke:
        raise ValueError("smoke has no formal final")
    with runtime():
        return execute(a, role)


if __name__ == "__main__":
    raise SystemExit(main())
