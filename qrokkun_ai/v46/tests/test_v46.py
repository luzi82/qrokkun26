"""Focused unit, oracle, pool, smoke, and closure tests for Pv46 (AGENTS.md §2.2 compliant)."""
from __future__ import annotations

import copy
import importlib.util
import json
import tarfile
import time
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from qrokkun_env import constants as C
from qrokkun_env.env import ACTIONS
from qrokkun_ai.v21.agents.player_v21 import argmax_action_v21, state_dict_sha256
from qrokkun_ai.v24.core import Spawner, file_hash
from qrokkun_ai.v31 import core
from qrokkun_ai.v46 import (
    adapter,
    episode,
    final,
    fingerprint,
    initialization,
    learner,
    model,
    protocol,
    roles,
    run,
    teacher,
)


def _make_obs(
    px: float = model.CX,
    py: float = model.CY,
    bullets_px: list[tuple[float, float, float, float]] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build single-row (player[1,6], bullets[1,64,4], pad[1,64]) from world coordinates."""
    nx = (px - model.CX) / model.HALF_W
    ny = (py - model.CY) / model.HALF_H
    left_min = C.FIELD_X + C.PLAYER_MARGIN
    right_max = C.FIELD_X + C.FIELD_W - C.PLAYER_MARGIN
    p = torch.tensor(
        [[nx, ny, (px - left_min) / C.FIELD_W, (right_max - px) / C.FIELD_W, 0.25, 0.0]],
        dtype=torch.float32,
    )
    b = torch.zeros((1, 64, 4), dtype=torch.float32)
    b[:, :, 2:] = 2.0
    pad = torch.ones((1, 64), dtype=torch.bool)
    for i, (bx, by, bvx, bvy) in enumerate(bullets_px or []):
        b[0, i, 0] = (bx - px) / C.FIELD_W
        b[0, i, 1] = (by - py) / C.FIELD_H
        b[0, i, 2] = bvx / 200.0
        b[0, i, 3] = bvy / 200.0
        pad[0, i] = False
    return p, b, pad


def test_player_v46_permutation_invariance_zero_bullets_and_n1_parity():
    net = initialization.random_player_v46(17).eval()
    c = roles.arm_contract("Pv46")
    assert state_dict_sha256(net.state_dict()) == c["initial_player_state_sha"]
    assert initialization.actor_state_sha(net) == c["initial_actor_state_sha"]
    assert initialization.critic_state_sha(net) == c["initial_critic_state_sha"]

    # Disjoint & 100%-covering actor/critic parameter ownership
    ap = net.actor_parameters()
    cp = net.critic_parameters()
    assert len(ap) > 0 and len(cp) > 0
    assert set(id(x) for x in ap).isdisjoint(set(id(x) for x in cp))
    assert len(ap) + len(cp) == len(list(net.parameters()))

    # Metadata strict roundtrip + rejection of bool/float version
    meta = net.architecture_metadata()
    net2 = model.PlayerV46.from_metadata(meta)
    net2.load_state_dict(net.state_dict(), strict=True)
    assert state_dict_sha256(net2.state_dict()) == c["initial_player_state_sha"]
    with pytest.raises(ValueError):
        model.PlayerV46.from_metadata({**meta, "architecture_version": True})
    with pytest.raises(ValueError):
        model.PlayerV46.from_metadata({**meta, "architecture_version": 1.0})

    # Permutation invariance across live bullets AND padding slots
    bl = [
        (model.CX + 18.0, model.CY - 12.0, -60.0, 40.0),
        (model.CX - 25.0, model.CY + 8.0, 90.0, -20.0),
        (model.CX + 5.0, model.CY + 30.0, 10.0, -120.0),
        (model.CX - 14.0, model.CY - 22.0, 45.0, 75.0),
    ]
    p, b, pad = _make_obs(model.CX + 20.0, model.CY - 15.0, bl)
    perm_idx = torch.tensor([17, 3, 55, 0], dtype=torch.long)
    b_perm = torch.zeros_like(b)
    b_perm[:, :, 2:] = 2.0
    pad_perm = torch.ones_like(pad)
    for src, dst in enumerate(perm_idx.tolist()):
        b_perm[0, dst] = b[0, src]
        pad_perm[0, dst] = False

    with torch.no_grad():
        d1, v1 = net(p, b, pad)
        d_perm, v_perm = net(p, b_perm, pad_perm)
        # Batched path (N=2) vs N=1 compacted fast path
        d_bat, v_bat = net(p.repeat(2, 1), b.repeat(2, 1, 1), pad.repeat(2, 1))
    assert float((d1.logits - d_perm.logits).abs().max().item()) < 1e-5
    assert float((v1 - v_perm).abs().max().item()) < 1e-5
    assert float((d1.logits - d_bat.logits[:1]).abs().max().item()) < 1e-5
    assert float((v1 - v_bat[:1]).abs().max().item()) < 1e-5

    # 0-live-bullet finite forward & backward
    p0, b0, pad0 = _make_obs(model.CX, model.CY, [])
    net.train()
    d0, v0 = net(p0.repeat(2, 1), b0.repeat(2, 1, 1), pad0.repeat(2, 1))
    loss0 = d0.logits.pow(2).mean() + v0.pow(2).mean()
    loss0.backward()
    assert torch.isfinite(d0.logits).all() and torch.isfinite(v0).all()
    assert all(torch.isfinite(x.grad).all() for x in net.parameters() if x.grad is not None)


def test_teacher_v46_deterministic_oracles_and_batch_invariance():
    # (a) 0-bullet normal row -> player far right (+100, 0), should move west ('w' = index 7) toward center
    p_empty, b_empty, pad_empty = _make_obs(model.CX + 100.0, model.CY, [])
    h_a, s_a, c_a = teacher.compute_teacher_v46(p_empty, b_empty, pad_empty)
    assert c_a.item() is False
    assert h_a.item() == ACTIONS.index("w")

    # (b) Normal H12-safe corridor: bullet directly east approaching fast; west/north/south are H12-safe
    p_norm, b_norm, pad_norm = _make_obs(
        model.CX, model.CY, [(model.CX + 12.0, model.CY, -80.0, 0.0)]
    )
    h_b, s_b, c_b = teacher.compute_teacher_v46(p_norm, b_norm, pad_norm)
    assert c_b.item() is False
    assert h_b.item() != ACTIONS.index("e")

    # (c) Critical H1-dominance & Stage-1 absorbing death:
    # Surround player with a dense ring at radius 8.2px (all straight H12 paths collide),
    # leaving ONLY 'e' (dx=+1.7px/frame) with H1>0 while 'w'/'n'/'s'/etc hit at frame 1 or 2!
    ring = []
    # Put bullets blocking idle/n/ne/se/s/sw/w/nw on frame 1 (dist <= 6.6 after 1 step),
    # and one east bullet at +15px moving west at 60px/s so 'e' survives frame 1..3 (H1>0)
    # and can turn 'n' or 's' in Stage 2!
    ring.append((model.CX - 6.0, model.CY, 0.0, 0.0))       # blocks idle, w, nw, sw at H1
    ring.append((model.CX, model.CY - 6.5, 0.0, 0.0))       # blocks n, ne, nw at H1
    ring.append((model.CX, model.CY + 6.5, 0.0, 0.0))       # blocks s, se, sw at H1
    ring.append((model.CX + 14.0, model.CY, -60.0, 0.0))    # blocks straight 'e' within H12, safe at H1..3
    p_crit, b_crit, pad_crit = _make_obs(model.CX, model.CY, ring)
    h_c, s_c, c_c = teacher.compute_teacher_v46(p_crit, b_crit, pad_crit)
    assert c_c.item() is True
    assert h_c.item() == ACTIONS.index("e")
    probs_c = F.softmax(s_c, dim=-1)[0]
    assert torch.isfinite(s_c).all()
    # Idle is H1-fatal (distance 6.0 < 6.6), so critical soft target must assign exact 0.0 probability!
    assert probs_c[ACTIONS.index("idle")].item() == 0.0
    assert probs_c[ACTIONS.index("e")].item() > 0.5

    # (d) Stage-2 turn escape beats straight-line H12 death:
    # A moving bullet approaches (CX, CY) from south-west, stationary bullets block all straight H12
    # directions (w, nw, sw, s, se, n, ne, and straight e at CX+15), while going 'e' for 3 frames
    # (to CX+5.1, CY) then turning 'n' escapes cleanly out the open north-east corridor for all 18 frames!
    box = [
        (model.CX, model.CY + 8.5, 0.0, -60.0),         # kills idle/s at step 2; 'e' moves +3.4px -> safe!
        (model.CX - 9.0, model.CY, 0.0, 0.0),           # blocks w
        (model.CX - 8.0, model.CY - 8.0, 0.0, 0.0),     # blocks nw
        (model.CX - 8.0, model.CY + 8.0, 0.0, 0.0),     # blocks sw
        (model.CX + 8.0, model.CY + 8.0, 0.0, 0.0),     # blocks se
        (model.CX, model.CY - 9.0, 0.0, 0.0),           # blocks n at step 2
        (model.CX + 15.0, model.CY, 0.0, 0.0),          # blocks straight e within H12, safe at d1=3 (dx=5.1)
        (model.CX + 14.0, model.CY - 14.0, 0.0, 0.0),   # blocks straight ne within H12
    ]
    p_turn, b_turn, pad_turn = _make_obs(model.CX, model.CY, box)
    h_d, s_d, c_d = teacher.compute_teacher_v46(p_turn, b_turn, pad_turn)
    assert c_d.item() is True
    assert h_d.item() == ACTIONS.index("e")
    assert torch.isfinite(s_d).all()

    # (e) Stage-1 frame-2 absorbing death: bullet at (CX - 8.5, CY) kills 'w' at frame 2 (step 2: dx=-3.4 -> dist=5.1<6.6)
    # while 'e' survives to frame 5+ before hitting (CX + 15.0, CY). 'e' must strictly outscore 'w' in soft_logits.
    s1_box = [
        (model.CX - 8.5, model.CY, 0.0, 0.0),
        (model.CX, model.CY - 7.5, 0.0, 0.0),
        (model.CX, model.CY + 7.5, 0.0, 0.0),
        (model.CX + 15.0, model.CY, 0.0, 0.0),
        (model.CX + 11.0, model.CY - 11.0, 0.0, 0.0),
        (model.CX + 11.0, model.CY + 11.0, 0.0, 0.0),
        (model.CX - 11.0, model.CY - 11.0, 0.0, 0.0),
        (model.CX - 11.0, model.CY + 11.0, 0.0, 0.0),
    ]
    p_s1, b_s1, pad_s1 = _make_obs(model.CX, model.CY, s1_box)
    h_e, s_e, c_e = teacher.compute_teacher_v46(p_s1, b_s1, pad_s1)
    assert c_e.item() is True
    assert s_e[0, ACTIONS.index("e")].item() > s_e[0, ACTIONS.index("w")].item() + 10.0

    # Batch-order independence across mixed normal + critical batch
    p_mix = torch.cat([p_empty, p_norm, p_crit, p_turn], dim=0)
    b_mix = torch.cat([b_empty, b_norm, b_crit, b_turn], dim=0)
    pad_mix = torch.cat([pad_empty, pad_norm, pad_crit, pad_turn], dim=0)
    hm, sm, cm = teacher.compute_teacher_v46(p_mix, b_mix, pad_mix)
    rev = torch.tensor([3, 2, 1, 0])
    hr, sr, cr = teacher.compute_teacher_v46(p_mix[rev], b_mix[rev], pad_mix[rev])
    assert torch.equal(hm, torch.cat([h_a, h_b, h_c, h_d]))
    assert torch.equal(cm, torch.cat([c_a, c_b, c_c, c_d]))
    assert torch.equal(hm[rev], hr)
    assert torch.equal(cm[rev], cr)
    assert float((sm[rev] - sr).abs().max().item()) < 1e-5


def test_learner_critical_weighting_encoders_update_and_edge_cases():
    net = initialization.random_player_v46(17)
    # Build synthetic trajectories mixing normal and critical rows
    p_norm, b_norm, pad_norm = _make_obs(model.CX + 50.0, model.CY, [(model.CX - 40.0, model.CY, 0.0, 0.0)])
    ring = [
        (model.CX - 6.0, model.CY, 0.0, 0.0),
        (model.CX, model.CY - 6.5, 0.0, 0.0),
        (model.CX, model.CY + 6.5, 0.0, 0.0),
        (model.CX + 14.0, model.CY, -60.0, 0.0),
    ]
    p_crit, b_crit, pad_crit = _make_obs(model.CX, model.CY, ring)

    pl = torch.cat([p_norm, p_norm, p_norm, p_norm, p_crit], dim=0).numpy()
    bu = torch.cat([b_norm, b_norm, b_norm, b_norm, b_crit], dim=0).numpy()
    pa = torch.cat([pad_norm, pad_norm, pad_norm, pad_norm, pad_crit], dim=0).numpy()
    ep = core.EpisodeTrajectory(
        seed=1,
        frames=5,
        terminated=True,
        censored=False,
        truncated=False,
        bootstrap_value=0.0,
        elapsed=5 / 60.0,
        player=pl,
        bullets=bu,
        pad=pa,
        actions=np.array([0, 1, 2, 3, 4], dtype=np.int64),
        log_probs=np.full(5, -2.2, dtype=np.float32),
        values=np.array([0.1, 0.1, 0.1, 0.1, 0.1], dtype=np.float32),
        rewards=np.array([1 / 60, 1 / 60, 1 / 60, 1 / 60, 1 / 60 - 5.0], dtype=np.float32),
        dones=np.array([False, False, False, False, True], dtype=np.bool_),
    )
    batch = learner.assemble_batch([ep], net, "cpu")
    w = batch["teacher_weights"]
    ic = batch["is_critical"]
    assert int(ic.sum().item()) == 1
    assert float(w.mean().item()) == pytest.approx(1.0, abs=1e-6)
    assert float(w[ic][0].item() / w[~ic][0].item()) == pytest.approx(5.0, rel=1e-5)

    # Snapshot ALL 4 learned blocks before train() to verify BOTH bullet encoders receive gradients!
    before_pb = copy.deepcopy(net.policy_b_enc_net.state_dict())
    before_vb = copy.deepcopy(net.value_b_enc_net.state_dict())
    oa, oc = learner.optimizers(net)
    m = learner.train(net, oa, oc, batch, generator=torch.Generator().manual_seed(7), minibatch=4)
    assert m["n_samples"] == 5 and m["n_steps"] == 8  # 4 epochs * ceil(5/4)=2
    assert run.adam_steps(oa) == 8 and run.adam_steps(oc) == 8
    assert any(not torch.equal(v, before_pb[k]) for k, v in net.policy_b_enc_net.state_dict().items())
    assert any(not torch.equal(v, before_vb[k]) for k, v in net.value_b_enc_net.state_dict().items())
    assert m["teacher_agreement_critical"] is not None
    assert m["h1_fatal_rate_critical"] is not None

    # Singleton N=1 + zero-critical edge case: EV == 0.0, critical metrics == None
    ep1 = core.EpisodeTrajectory(
        seed=2,
        frames=1,
        terminated=True,
        censored=False,
        truncated=False,
        bootstrap_value=0.0,
        elapsed=1 / 60.0,
        player=p_norm.numpy(),
        bullets=b_norm.numpy(),
        pad=pad_norm.numpy(),
        actions=np.array([0], dtype=np.int64),
        log_probs=np.array([-2.2], dtype=np.float32),
        values=np.array([0.0], dtype=np.float32),
        rewards=np.array([1 / 60 - 5.0], dtype=np.float32),
        dones=np.array([True], dtype=np.bool_),
    )
    b1 = learner.assemble_batch([ep1], net, "cpu")
    m1 = learner.train(net, oa, oc, b1, generator=torch.Generator().manual_seed(9), minibatch=4)
    assert m1["explained_variance"] == 0.0
    assert m1["n_critical"] == 0
    assert m1["teacher_agreement_critical"] is None
    assert m1["h1_fatal_rate_critical"] is None


def test_spawned_worker_pool_runs_player_v46_and_pure_hazard_reward(tmp_path):
    p = initialization.random_player_v46(17)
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

        live_alive_rewards = []
        death_rewards = []
        for ep in trajs:
            has_live = ~ep.pad.all(axis=-1)
            mask = has_live & (~ep.dones)
            live_alive_rewards.extend(ep.rewards[mask].tolist())
            if ep.terminated:
                death_rewards.append(float(ep.rewards[-1]))
        assert len(live_alive_rewards) > 0, "expected nonempty live-bullet non-death frames"
        assert len(death_rewards) > 0, "expected nonempty true-death frames"
        dt = 1.0 / 60.0
        assert all(r == pytest.approx(dt, abs=1e-6) for r in live_alive_rewards)
        assert all(r == pytest.approx(dt - 5.0, abs=1e-5) for r in death_rewards)

        stats = pool.shutdown_and_stats()
        assert len(stats) == 1
        assert stats[0]["source_tree_sha"] == fingerprint.source_digest()
        assert stats[0]["frozen_S_verified"] is True
        assert stats[0]["cuda_initialized"] is False
    finally:
        pool.close()


def test_roles_fingerprint_archive_and_seed_windows(tmp_path):
    assert roles.stage_module("Pv46", "train") == "qrokkun_ai.v46.run"
    assert roles.stage_module("Pv46", "final") == "qrokkun_ai.v46.final"
    assert importlib.util.find_spec(roles.stage_module("Pv46", "train")) is not None
    assert importlib.util.find_spec(roles.stage_module("Pv46", "final")) is not None
    with pytest.raises(ValueError):
        roles.arm_package("Pv45")

    rl_all = [s for u in range(1, 1001) for s in protocol.training_seeds(u, 20)]
    assert rl_all == list(range(100000, 120000))
    assert not (set(rl_all) & set(range(600000, 600016)))
    assert not (set(rl_all) & set(protocol.FINAL_SEEDS))

    from qrokkun_ai.v40.fingerprint import source_files as base_files

    files = fingerprint.source_files()
    assert set(base_files()) <= set(files)
    assert all("tests" not in p.parts for p in files)
    assert all("v44" not in p.parts and "v45" not in p.parts for p in files)

    dst = tmp_path / "source.tar"
    protocol.archive_source("a" * 40, dst)
    with tarfile.open(dst) as a:
        assert set(a.getnames()) == {str(p.relative_to(fingerprint.ROOT)) for p in files}
        assert a.pax_headers["qrokkun.source_commit"] == "a" * 40


def test_formal_closure_rl_only_best_and_semantic_mismatch(tmp_path):
    out = tmp_path / "run"
    out.mkdir()
    c = roles.arm_contract("Pv46")
    protocol.archive_source("b" * 40, out / "source.tar")
    digest = fingerprint.source_digest()

    workers = [
        {
            "pid": 3000 + i,
            "source_tree_sha": digest,
            "frozen_S_verified": True,
            "cuda_initialized": False,
            "tasks": 5,
            "cpu_s": 1.0,
            "wall_s": 2.0,
        }
        for i in range(10)
    ]
    (out / "workers.json").write_text(json.dumps(workers))

    u_lines = []
    cum = 0
    for u in range(1, 1001):
        seeds = protocol.training_seeds(u, 20)
        cum += 4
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
                    "ordinary_actor_cumulative": cum,
                    "ordinary_critic_cumulative": cum,
                    "actor_total": cum,
                    "critic_total": cum,
                    "metrics": {"n_samples": 400},
                }
            )
        )
    (out / "updates.jsonl").write_text("\n".join(u_lines) + "\n")

    ckpt_states = {}
    ckpt_hashes = {}
    for u in protocol.SCHEDULE:
        name = f"checkpoint-{u:06d}.pt"
        (out / name).write_bytes(f"ckpt-{u}".encode())
        ckpt_states[name] = f"state-{u}"
        ckpt_hashes[name] = file_hash(out / name)
        per_ep = 6200 if u == 0 else (5500 if u == 40 else 4000)
        eps = [
            {"seed": sd, "frames": per_ep, "death": True, "censored": False, "cap_frames": 7200}
            for sd in range(600000, 600016)
        ]
        (out / f"evaluation-{u:06d}.json").write_text(
            json.dumps({"update": u, "total_frames": per_ep * 16, "episodes": eps})
        )

    for label, u in (("initial", 0), ("best", 40), ("latest", 1000), ("terminal", 1000)):
        (out / f"{label}.json").write_text(json.dumps({"update": u, "checkpoint": f"checkpoint-{u:06d}.pt"}))

    semantic = {
        **{k: c[k] for k in final.SEMANTIC_KEYS},
        "hyperparameters": run.arm_hyperparameters("Pv46"),
        "schema": "pv46_manifest_v1",
        "nonformal": False,
        "source_tree_sha": digest,
        "checkpoint_boundaries": protocol.SCHEDULE,
        "validation_boundaries": protocol.SCHEDULE,
        "best_selection_boundaries": protocol.RL_SCHEDULE,
    }
    manifest_obj = {"arm": "Pv46", "semantic": semantic, "source_archive_sha": file_hash(out / "source.tar")}
    (out / "manifest.json").write_text(json.dumps(manifest_obj))
    (out / "status.json").write_text(
        json.dumps({"status": "complete", "completed_updates": 1000, "target_updates": 1000, "errors": [], "owner_stop": []})
    )
    closed = {
        "formal": True,
        "completed_updates": 1000,
        "latest_validated_update": 1000,
        "workers_stats": {"path": "workers.json", "sha256": file_hash(out / "workers.json")},
        "worker_pids": [w["pid"] for w in workers],
        "best_update": 40,
        "source_tree_sha": digest,
        "manifest_sha": file_hash(out / "manifest.json"),
        "checkpoint_states": ckpt_states,
        "checkpoint_hashes": ckpt_hashes,
    }
    (out / "closed.json").write_text(json.dumps(closed))

    # Passes even when u=0 scored higher than u=40
    final.closure(out)

    # Rejects u=0 as best_update
    (out / "closed.json").write_text(json.dumps({**closed, "best_update": 0}))
    with pytest.raises(ValueError, match="RL_SCHEDULE"):
        final.closure(out)

    # Rejects nonformal smoke
    (out / "closed.json").write_text(json.dumps({**closed, "formal": False}))
    with pytest.raises(ValueError, match="formal"):
        final.closure(out)

    # Rejects semantic mismatch on critical_weight
    bad_m = copy.deepcopy(manifest_obj)
    bad_m["semantic"]["critical_weight"] = 1.0
    (out / "manifest.json").write_text(json.dumps(bad_m))
    (out / "closed.json").write_text(json.dumps({**closed, "manifest_sha": file_hash(out / "manifest.json")}))
    with pytest.raises(ValueError, match="critical_weight"):
        final.closure(out)


def test_smoke_cli_end_to_end_cpu(tmp_path, monkeypatch):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        s = Spawner()
    s_file = tmp_path / "spawner.pt"
    s_file.write_bytes(b"fake-spawner")
    ctrl_pins = tmp_path / "pins.json"
    ctrl_pins.write_text("{}")

    monkeypatch.setattr(run, "consume_control", lambda *a, **kw: {"ok": "pin"})
    monkeypatch.setattr(run, "locked_spawner", lambda *a, **kw: copy.deepcopy(s))

    out_dir = tmp_path / "smoke_out"
    scratch = tmp_path / "scratch"
    scratch.mkdir()

    rc = run.main(
        [
            "--out-dir", str(out_dir),
            "--source-commit", "c" * 40,
            "--spawner-checkpoint", str(s_file),
            "--control-dir", str(tmp_path),
            "--control-pins", str(ctrl_pins),
            "--scratch", str(scratch),
            "--stop-path", str(tmp_path / "STOP"),
            "--deadline-epoch", str(time.time() + 3600),
            "--device", "cpu",
            "--smoke",
        ]
    )
    assert rc == 0
    manifest = json.loads((out_dir / "manifest.json").read_text())
    assert manifest["semantic"]["nonformal"] is True
    assert manifest["semantic"]["observation_mode"] == "unfiltered_v21"
    assert manifest["semantic"]["critical_weight"] == 5.0
    closed = json.loads((out_dir / "closed.json").read_text())
    assert closed["formal"] is False
    assert closed["completed_updates"] == 2
    assert closed["best_update"] in (1, 2)
    u_rows = [json.loads(l) for l in (out_dir / "updates.jsonl").read_text().splitlines() if l.strip()]
    assert len(u_rows) == 2
    ck0 = torch.load(out_dir / "checkpoint-000000.pt", map_location="cpu", weights_only=False)
    ck2 = torch.load(out_dir / "checkpoint-000002.pt", map_location="cpu", weights_only=False)
    assert ck2["actor_state_sha"] != ck0["actor_state_sha"]
    assert ck2["critic_state_sha"] != ck0["critic_state_sha"]
    rebuilt = model.PlayerV46.from_metadata(ck2["architecture"])
    rebuilt.load_state_dict(ck2["model"], strict=True)
    assert state_dict_sha256(rebuilt.state_dict()) == ck2["state_sha"]
    # Verify argmax_action_v21 compatibility on a real Gv36 env
    from qrokkun_env.gv36 import Gv36Env
    env = Gv36Env(seed=7)
    env.reset(seed=7)
    assert 0 <= argmax_action_v21(rebuilt, env, torch.device("cpu")) < len(ACTIONS)
