"""Focused unit, contract, and lifecycle tests for Pv44 (AGENTS.md §2.2 compliant)."""
from __future__ import annotations

import copy
import json
import tarfile
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from qrokkun_ai.v21.agents.player_v21 import state_dict_sha256
from qrokkun_ai.v24.core import Spawner, file_hash
from qrokkun_ai.v31 import core
from qrokkun_ai.v35.model import PlayerV35
from qrokkun_ai.v44 import (
    adapter,
    episode,
    final,
    fingerprint,
    learner,
    protocol,
    reference,
    roles,
    run,
    supervise,
)


def _tiny_models(seed: int = 91):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        student = PlayerV35(8)
        ref = copy.deepcopy(student).eval().requires_grad_(False)
    return student, ref


def _synthetic_batch(net: PlayerV35, n: int = 5):
    p = torch.randn(n, 6) * 0.2
    b = torch.zeros(n, 64, 4)
    pad = torch.ones(n, 64, dtype=torch.bool)
    with torch.no_grad():
        d, v = net(p, b, pad)
        a = d.logits.argmax(-1)
    return {
        "player": p,
        "bullets": b,
        "pad": pad,
        "actions": a,
        "old_log_probs": d.log_prob(a),
        "values": v,
        "returns": torch.linspace(-0.8, 0.4, n),
        "advantages": torch.linspace(-1.0, 1.0, n),
    }


def test_shaped_reward_v44_alive_death_and_censored():
    env_alive = SimpleNamespace(px=100.0, py=100.0, bullets=[SimpleNamespace(x=140.0, y=100.0)], dead=False)
    r_alive = episode.shaped_reward_v44(env_alive, 1.0 / 60.0, False)
    assert r_alive == pytest.approx(1.0 / 60.0 + 0.003 * 0.5)

    env_dead = SimpleNamespace(px=100.0, py=100.0, bullets=[], dead=True)
    r_dead = episode.shaped_reward_v44(env_dead, 1.0 / 60.0, True)
    assert r_dead == pytest.approx(1.0 / 60.0 - 5.0)

    # Censored truncation (done=False, dead=False) must NOT apply death penalty.
    env_censored = SimpleNamespace(px=100.0, py=100.0, bullets=[], dead=False)
    r_trunc = episode.shaped_reward_v44(env_censored, 1.0 / 60.0, False)
    assert r_trunc == pytest.approx(1.0 / 60.0)


def test_assemble_batch_short_horizon_gae_and_truncation():
    student, _ = _tiny_models()
    # Episode 1: true death at t=1
    ep_dead = core.EpisodeTrajectory(
        seed=1,
        frames=2,
        terminated=True,
        censored=False,
        truncated=False,
        bootstrap_value=99.0,  # ignored on true death
        elapsed=2 / 60,
        player=np.zeros((2, 6), dtype=np.float32),
        bullets=np.zeros((2, 64, 4), dtype=np.float32),
        pad=np.ones((2, 64), dtype=np.bool_),
        actions=np.array([0, 1], dtype=np.int64),
        log_probs=np.array([-2.0, -2.0], dtype=np.float32),
        values=np.array([0.1, 0.2], dtype=np.float32),
        rewards=np.array([0.02, -4.98], dtype=np.float32),
        dones=np.array([False, True], dtype=np.bool_),
    )
    # Episode 2: truncated at t=1 (bootstrap_value used)
    ep_trunc = core.EpisodeTrajectory(
        seed=2,
        frames=2,
        terminated=False,
        censored=True,
        truncated=True,
        bootstrap_value=0.5,
        elapsed=2 / 60,
        player=np.zeros((2, 6), dtype=np.float32),
        bullets=np.zeros((2, 64, 4), dtype=np.float32),
        pad=np.ones((2, 64), dtype=np.bool_),
        actions=np.array([0, 0], dtype=np.int64),
        log_probs=np.array([-2.0, -2.0], dtype=np.float32),
        values=np.array([0.3, 0.4], dtype=np.float32),
        rewards=np.array([0.02, 0.02], dtype=np.float32),
        dones=np.array([False, False], dtype=np.bool_),
    )
    batch = learner.assemble_batch([ep_dead, ep_trunc], student, "cpu")
    g, l, sc = learner.GAMMA, learner.LAM, learner.REWARD_SCALE
    # Check dead episode step 1 and step 0
    d1 = (-4.98 * sc) - 0.2
    d0 = (0.02 * sc) + g * 0.2 - 0.1
    a0 = d0 + g * l * d1
    assert batch["advantages"][0].item() == pytest.approx(a0, rel=1e-5)
    assert batch["advantages"][1].item() == pytest.approx(d1, rel=1e-5)
    assert batch["returns"][1].item() == pytest.approx(d1 + 0.2, rel=1e-5)
    # Check truncated episode step 1 bootstraps from 0.5
    td1 = (0.02 * sc) + g * 0.5 - 0.4
    assert batch["advantages"][3].item() == pytest.approx(td1, rel=1e-5)


def test_warmup_critic_freezes_actor_and_handles_b1_minibatch():
    student, _ = _tiny_models()
    # n=5 with minibatch=4 forces a final B=1 minibatch to verify non-broadcasting squeeze(-1).
    batch = _synthetic_batch(student, n=5)
    actor_before = reference.actor_state_sha(student)
    critic_before = reference.critic_state_sha(student)
    oa, oc = learner.optimizers(student)

    metrics = learner.warmup_critic(
        student, oc, batch, generator=torch.Generator().manual_seed(7), minibatch=4
    )
    assert reference.actor_state_sha(student) == actor_before
    assert reference.critic_state_sha(student) != critic_before
    assert run.adam_steps(oa) == 0
    assert run.adam_steps(oc) == 4 * 2  # 4 epochs * ceil(5/4)
    assert all(p.requires_grad for p in student.actor_parameters())
    assert all(p.grad is None for p in student.actor_parameters())
    assert metrics["n_samples"] == 5
    assert np.isfinite(metrics["value_loss"]) and np.isfinite(metrics["explained_variance"])


def test_train_reverse_kl_zero_at_ref_and_positive_when_diverged():
    student, ref = _tiny_models()
    batch = _synthetic_batch(student, n=6)
    ref_before = copy.deepcopy(ref.state_dict())

    # Verify zero KL when student == ref before any update via ppo_weight=0, entropy=0, kl_coef=1.0
    oa, oc = learner.optimizers(student)
    m0 = learner.train(
        student,
        ref,
        oa,
        oc,
        batch,
        generator=torch.Generator().manual_seed(7),
        ppo_weight=0.0,
        kl_coef=1.0,
        entropy_coef=0.0,
    )
    assert m0["kl_ref"] == pytest.approx(0.0, abs=1e-6)
    assert m0["ref_agreement"] == pytest.approx(1.0)

    # Perturb student actor away from ref and run real KL-PPO
    with torch.no_grad():
        student.policy_head.bias.add_(torch.linspace(-1.0, 1.0, 9))
    oa2, oc2 = learner.optimizers(student)
    m1 = learner.train(
        student, ref, oa2, oc2, batch, generator=torch.Generator().manual_seed(7)
    )
    assert m1["kl_ref"] > 0.01
    assert all(torch.equal(v, ref_before[k]) for k, v in ref.state_dict().items())
    assert all(p.grad is None for p in ref.parameters())
    assert run.adam_steps(oa2) == run.adam_steps(oc2) == 4


def test_train_rejects_unfrozen_ref_and_detects_nonfinite():
    student, ref = _tiny_models()
    batch = _synthetic_batch(student, n=4)
    oa, oc = learner.optimizers(student)

    ref.train()
    with pytest.raises(ValueError, match="frozen"):
        learner.train(student, ref, oa, oc, batch, generator=torch.Generator().manual_seed(1))
    ref.eval().requires_grad_(True)
    with pytest.raises(ValueError, match="frozen"):
        learner.train(student, ref, oa, oc, batch, generator=torch.Generator().manual_seed(1))

    ref.requires_grad_(False)
    bad_batch = dict(batch, returns=torch.full((4,), float("nan")))
    with pytest.raises(FloatingPointError):
        learner.train(student, ref, oa, oc, bad_batch, generator=torch.Generator().manual_seed(1))


def test_pool_worker_actually_executes_shaped_reward_v44(tmp_path):
    """Verify spawned worker pool binds v44.episode.run_episode (death penalty -5.0, not -1.0)."""
    p = PlayerV35(472)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        s = Spawner()
    pool = adapter.EpisodePool(
        search=False,
        root=tmp_path / "cache",
        stats_path=tmp_path / "workers.json",
        p_template=p,
        s_cpu=s,
        max_slots=2,
        max_cap=600,
        workers=1,
        pin_cores="off",
    )
    try:
        pool.sync_weights(p.state_dict(), policy_version=0)
        trajs = pool.collect([80000, 80001], 600, validation=False)
        assert len(trajs) == 2
        dead_eps = [ep for ep in trajs if ep.terminated]
        assert dead_eps, "expected at least one death within 600 frames for untrained PlayerV35"
        # v21 death reward is ~ -0.98; v44 death reward is ~ -4.98.
        assert all(ep.rewards[-1] < -4.0 for ep in dead_eps)
        stats = pool.shutdown_and_stats()
        assert len(stats) == 1 and stats[0]["source_tree_sha"] == fingerprint.source_digest()
    finally:
        pool.close()


def test_seed_windows_are_disjoint_and_contiguous():
    w_all = [s for w in range(1, 21) for s in protocol.warmup_seeds(w, 20)]
    rl_all = [s for u in range(1, 1001) for s in protocol.rl_training_seeds(u, 20)]
    assert w_all == list(range(80000, 80400))
    assert rl_all == list(range(100000, 120000))
    val_all = list(range(600000, 600016))
    assert not (set(w_all) & set(rl_all))
    assert not (set(w_all) & set(val_all))
    assert not (set(w_all) & set(protocol.FINAL_SEEDS))


def test_role_contract_fingerprint_and_archive(tmp_path):
    assert roles.stage_module("Pv44", "train") == "qrokkun_ai.v44.run"
    assert roles.stage_module("Pv44", "final") == "qrokkun_ai.v44.final"
    with pytest.raises(ValueError):
        roles.arm_package("Pv43")

    c = roles.arm_contract("Pv44")
    assert c["teacher_enabled"] is False
    assert c["dagger_weight"] == 0.0
    assert c["kl_coef"] == 0.02
    assert c["gamma"] == 0.993 and c["lam"] == 0.97 and c["death_penalty"] == 5.0
    assert run.arm_hyperparameters("Pv44")["actor_lr"] == 1e-4

    from qrokkun_ai.v40.fingerprint import source_files as base_files

    assert set(base_files()) <= set(fingerprint.source_files())
    assert all("tests" not in p.parts for p in fingerprint.source_files())
    dst = tmp_path / "source.tar"
    protocol.archive_source("b" * 40, dst)
    with tarfile.open(dst) as a:
        assert set(a.getnames()) == {str(p.relative_to(fingerprint.ROOT)) for p in fingerprint.source_files()}
        assert a.pax_headers["qrokkun.source_commit"] == "b" * 40


def test_closure_enforces_rl_only_best_and_warmup_reconciliation(tmp_path):
    """In-memory synthetic closure fixture proving u=0 is excluded from BEST and warmup/RL steps reconcile."""
    out = tmp_path / "run"
    out.mkdir()
    c = roles.arm_contract("Pv44")
    protocol.archive_source("c" * 40, out / "source.tar")
    digest = fingerprint.source_digest()

    # Workers file
    workers = [
        {"pid": 1000 + i, "source_tree_sha": digest, "frozen_S_verified": True, "cuda_initialized": False, "tasks": 5, "cpu_s": 1.0, "wall_s": 2.0}
        for i in range(10)
    ]
    (out / "workers.json").write_text(json.dumps(workers))

    # Warmup checkpoint + warmup.jsonl (20 updates, 20 eps each, 20 frames/ep = 400 frames -> 4 steps each)
    (out / "checkpoint-warmup.pt").write_bytes(b"warmup-bytes")
    w_lines = []
    w_cum = 0
    for w in range(1, 21):
        seeds = protocol.warmup_seeds(w, 20)
        w_cum += 4
        w_lines.append(
            json.dumps(
                {
                    "warmup_update": w,
                    "frames": 400,
                    "seeds": seeds,
                    "episodes": [
                        {"seed": sd, "frames": 20, "death": True, "censored": False, "cap_frames": 7200}
                        for sd in seeds
                    ],
                    "attempted_episodes": 20,
                    "completed_episodes": 20,
                    "expected_critic_steps": 4,
                    "critic_delta": 4,
                    "critic_cumulative": w_cum,
                    "actor_steps": 0,
                    "actor_state_sha": c["initial_actor_state_sha"],
                    "metrics": {"n_samples": 400},
                }
            )
        )
    (out / "warmup.jsonl").write_text("\n".join(w_lines) + "\n")

    # RL updates.jsonl (1000 updates, 400 frames each -> 4 steps each)
    u_lines = []
    a_cum = c_cum = 0
    for u in range(1, 1001):
        seeds = protocol.rl_training_seeds(u, 20)
        a_cum += 4
        c_cum += 4
        u_lines.append(
            json.dumps(
                {
                    "update": u,
                    "frames": 400,
                    "seeds": seeds,
                    "episodes": [
                        {"seed": sd, "frames": 20, "death": True, "censored": False, "cap_frames": 7200}
                        for sd in seeds
                    ],
                    "attempted_episodes": 20,
                    "completed_episodes": 20,
                    "epochs": 4,
                    "minibatch": 512,
                    "expected_ordinary_steps": 4,
                    "ordinary_actor_delta": 4,
                    "ordinary_critic_delta": 4,
                    "ordinary_actor_cumulative": a_cum,
                    "ordinary_critic_cumulative": c_cum,
                    "actor_total": a_cum,
                    "critic_total": w_cum + c_cum,
                    "metrics": {"n_samples": 400},
                }
            )
        )
    (out / "updates.jsonl").write_text("\n".join(u_lines) + "\n")

    # Evaluations: make u=0 HIGHER (99999) than all RL updates; RL peak at u=30 (80000)
    ckpt_states = {}
    ckpt_hashes = {}
    for u in protocol.SCHEDULE:
        name = f"checkpoint-{u:06d}.pt"
        (out / name).write_bytes(f"ckpt-{u}".encode())
        ckpt_states[name] = f"state-{u}"
        ckpt_hashes[name] = file_hash(out / name)
        per_ep = 6250 if u == 0 else (5000 if u == 30 else 4000)
        eps = [
            {"seed": sd, "frames": per_ep, "death": True, "censored": False, "cap_frames": 7200}
            for sd in range(600000, 600016)
        ]
        (out / f"evaluation-{u:06d}.json").write_text(
            json.dumps({"update": u, "total_frames": per_ep * 16, "episodes": eps})
        )

    for label, u in [("initial", 0), ("best", 30), ("latest", 1000), ("terminal", 1000)]:
        (out / f"{label}.json").write_text(json.dumps({"update": u, "checkpoint": f"checkpoint-{u:06d}.pt"}))

    semantic = {
        **{k: c[k] for k in (
            "updates", "warmup_updates", "episodes", "cap", "hidden", "workers", "seed",
            "teacher_enabled", "ppo_weight", "ppo_weight_mode", "kl_coef", "entropy_coef",
            "dagger_weight", "gamma", "lam", "death_penalty", "reward_scale", "actor_lr",
            "critic_lr", "initial_actor_state_sha", "initial_critic_state_sha",
            "initial_player_state_sha", "reference_policy",
        )},
        "hyperparameters": run.arm_hyperparameters("Pv44"),
        "schema": "pv44_manifest_v1",
        "nonformal": False,
        "source_tree_sha": digest,
        "checkpoint_boundaries": protocol.SCHEDULE,
        "validation_boundaries": protocol.SCHEDULE,
        "best_selection_boundaries": protocol.RL_SCHEDULE,
    }
    (out / "manifest.json").write_text(
        json.dumps({"arm": "Pv44", "semantic": semantic, "source_archive_sha": file_hash(out / "source.tar")})
    )
    (out / "status.json").write_text(
        json.dumps({"status": "complete", "completed_warmup": 20, "target_warmup": 20, "completed_updates": 1000, "target_updates": 1000, "errors": [], "owner_stop": []})
    )
    closed = {
        "formal": True,
        "completed_warmup": 20,
        "warmup_frames": 20 * 400,
        "warmup_critic_steps": w_cum,
        "warmup_checkpoint_sha": file_hash(out / "checkpoint-warmup.pt"),
        "completed_updates": 1000,
        "latest_validated_update": 1000,
        "reference_policy": c["reference_policy"],
        "ref_frozen_verified": True,
        "workers_stats": {"path": "workers.json", "sha256": file_hash(out / "workers.json")},
        "worker_pids": [w["pid"] for w in workers],
        "best_update": 30,
        "source_tree_sha": digest,
        "manifest_sha": file_hash(out / "manifest.json"),
        "checkpoint_states": ckpt_states,
        "checkpoint_hashes": ckpt_hashes,
    }
    (out / "closed.json").write_text(json.dumps(closed))

    # Valid closure passes even though u=0 had higher validation total_frames than u=30.
    final.closure(out)

    # Selecting u=0 as best_update must fail closed.
    bad = dict(closed, best_update=0)
    (out / "closed.json").write_text(json.dumps(bad))
    with pytest.raises(ValueError, match="RL_SCHEDULE"):
        final.closure(out)


def test_validate_inputs_and_stop_file(tmp_path):
    stop_file = tmp_path / "STOP"
    args = SimpleNamespace(
        scratch=str(tmp_path),
        deadline_epoch=time.time() + 3600,
        stop_path=str(stop_file),
        smoke=True,
        device="cpu",
    )
    assert run.validate_inputs(args) == tmp_path.resolve()
    stop_file.write_text("stop")
    with pytest.raises(InterruptedError):
        run.validate_inputs(args)


def test_smoke_cli_end_to_end_cpu(tmp_path, monkeypatch):
    """Full CPU --smoke (W=1, U=2, E=3, cap=180) verifying warmup, RL, actor immutability, and closure files."""
    # Mock pinned Pv37 control + reference loader with deterministic tiny synthetic assets
    ref_model = PlayerV35(472).eval().requires_grad_(False)
    ref_file = tmp_path / "ref.pt"
    ref_file.write_bytes(b"fake-ref")
    ref_ident = dict(roles.arm_contract("Pv44")["reference_policy"])
    fake_ref = reference.ReferencePolicy(model=ref_model, local=ref_file, identity=ref_ident)

    monkeypatch.setattr(run, "consume_control", lambda *a, **kw: {"ok": "pin"})
    monkeypatch.setattr(run, "load_reference_policy", lambda *a, **kw: fake_ref)
    monkeypatch.setattr(run, "verify_reference_policy", lambda *a, **kw: None)

    def _build_student(rp):
        st = PlayerV35(472)
        with torch.no_grad():
            for k, v in rp.model.state_dict().items():
                if k.startswith(reference.ACTOR_PREFIXES):
                    st.state_dict()[k].copy_(v)
        return st

    monkeypatch.setattr(run, "build_warmstart_student", _build_student)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        s = Spawner()
    s_file = tmp_path / "spawner.pt"
    s_file.write_bytes(b"fake-spawner")
    monkeypatch.setattr(run, "locked_spawner", lambda *a, **kw: copy.deepcopy(s))

    ctrl_pins = tmp_path / "pins.json"
    ctrl_pins.write_text("{}")
    out_dir = tmp_path / "smoke_out"
    scratch = tmp_path / "scratch"
    scratch.mkdir()

    rc = run.main(
        [
            "--out-dir", str(out_dir),
            "--source-commit", "d" * 40,
            "--spawner-checkpoint", str(s_file),
            "--control-dir", str(tmp_path),
            "--control-pins", str(ctrl_pins),
            "--reference-checkpoint", str(ref_file),
            "--scratch", str(scratch),
            "--stop-path", str(tmp_path / "STOP"),
            "--deadline-epoch", str(time.time() + 3600),
            "--device", "cpu",
            "--smoke",
        ]
    )
    assert rc == 0
    closed = json.loads((out_dir / "closed.json").read_text())
    assert closed["formal"] is False
    assert closed["completed_warmup"] == 1
    assert closed["completed_updates"] == 2
    assert closed["best_update"] in (1, 2)
    assert (out_dir / "checkpoint-warmup.pt").is_file()
    w_rows = [json.loads(l) for l in (out_dir / "warmup.jsonl").read_text().splitlines() if l.strip()]
    u_rows = [json.loads(l) for l in (out_dir / "updates.jsonl").read_text().splitlines() if l.strip()]
    assert len(w_rows) == 1 and w_rows[0]["actor_steps"] == 0
    assert len(u_rows) == 2
    assert u_rows[-1]["critic_total"] == closed["warmup_critic_steps"] + u_rows[-1]["ordinary_critic_cumulative"]
    assert u_rows[-1]["actor_total"] == u_rows[-1]["ordinary_actor_cumulative"]
    # Confirm actor actually updated during RL
    ck0 = torch.load(out_dir / "checkpoint-000000.pt", map_location="cpu", weights_only=False)
    ckw = torch.load(out_dir / "checkpoint-warmup.pt", map_location="cpu", weights_only=False)
    ck2 = torch.load(out_dir / "checkpoint-000002.pt", map_location="cpu", weights_only=False)
    assert ckw["actor_state_sha"] == ck0["actor_state_sha"]
    assert ckw["critic_state_sha"] != ck0["critic_state_sha"]
    assert ck2["actor_state_sha"] != ck0["actor_state_sha"]
