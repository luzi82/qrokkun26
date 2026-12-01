# Pv45: Pure Survival-Hazard Reward + Zero-Entropy Reverse-KL PPO (`qrokkun_ai/v45`)

* **Author:** luzi82 / hms-dev-gi-argon
* **Date:** 2026-12-01
* **Status:** Approved & Implemented — EGM Spec Review (`deleg_0d2b835c`) & Codex (`gpt-6.1-sol`) Code Review PASS

## 1. Superseded Decisions & Empirical Motivation (from `Pv44`)

* **`Pv44` (`35ffedd`, `0c597ed` — Superseded on reward shaping and entropy bonus):** Warm-started the `PlayerV35` actor from `Pv37 BEST u160` (`final64 = 69.965625s`), ran `W = 20` iterative synced critic warmup updates (`EV` rose from `+0.0024` to `+0.6611`), and ran `U = 1000 / E = 20` short-horizon reverse-KL PPO (`gamma=0.993, lam=0.97, death=-5.0, reward_scale=0.2, ppo=1.0, kl_coef=0.02, entropy_coef=0.005`).
  * `Pv44` achieved `PRIMARY BEST u950 = 66.2872s` (`-3.6784s` vs `Pv37 BEST`, 95% CI `[-7.6419, +0.3296]`) and `SECONDARY terminal u1000 = 64.6047s` (`-6.1180s` vs `Pv37 terminal`, CI `[-11.1203, -1.1286]`).
  * **Two concrete confounders observed in `Pv44`'s diagnostics:**
    1. **Mathematical temperature distortion from `kl_coef * KL(pi || pi_ref) - entropy_coef * H(pi)`:**
       Expanding the regularizer yields `sum_a pi(a) * [(kl_coef + entropy_coef) * log pi(a) - kl_coef * log pi_ref(a)]`, whose exact unconstrained minimizer is `pi*(a) ∝ pi_ref(a)^{kl_coef / (kl_coef + entropy_coef)}`. With `kl_coef = 0.02` and `entropy_coef = 0.005`, the regularizer's stationary point is `pi_ref^{0.80}` (temperature `T = 1.25`), actively blurring the converged `Pv37 BEST` policy! Empirically, `Pv44` entropy jumped from `0.968` at `u=1` to `1.114` at `u=10` and `1.15–1.19` through `u=1000`, coinciding with an immediate `validation16` drop from `77.69s` (`u=0`) to `60.89s` (`u=10`) before gradually recovering to `74.11s` (`u=950`).
    2. **Instantaneous-distance shaping on ~98% non-death frames:**
       `shaped_reward_v44` retained `v21`'s `+0.003 * min(d_min / 80.0, 1.0)` nearest-bullet Euclidean distance bonus. Under short-horizon `gamma = 0.993, lam = 0.97`, only ~60 frames preceding each of the 20 deaths (~1.7% of an update batch) carry strong terminal-death negative returns; on the remaining ~98% of frames, the only per-step reward variation comes from fleeing the instantaneously closest bullet (even bullets receding away from the player), misaligning the reward with true survival.
* **`Pv45` Decision (Branch A):** Keep the entire verified `Pv44` harness, warm-start, `W=20` iterative critic warmup, short-horizon GAE (`gamma=0.993, lam=0.97, death=-5.0, reward_scale=0.2`), `kl_coef=0.02`, `actor_lr=1e-4`, `critic_lr=1e-3`, and `U=1000 / E=20` budget **identical to `Pv44`**, changing **only** the two Branch-A confounders:
  1. Set **`entropy_coef = 0.0`** (so the reverse-KL regularizer `0.02 * KL(pi || pi_ref)` has its exact unconstrained stationary point at `pi* = pi_ref` (`T = 1.0`, zero blurring) while softly penalizing departure from `pi_ref`; `entropy` continues to be logged every update).
  2. Replace `shaped_reward_v44` with **pure survival/death hazard reward `shaped_reward_v45`**: `r = float(base) - (5.0 if (done and env.dead) else 0.0)` (removing `0.003 * min(d_min / 80.0, 1.0)`).

## 2. Scientific Question, Goals & Attribution Boundaries

### Scientific Question
Starting from `Pv37 BEST u160` (`69.965625s` on `final64`) under the exact `Pv44` warm-start + `W=20` iterative critic warmup + short-horizon reverse-KL PPO protocol, does removing both the `entropy_coef = 0.005` temperature distortion (`entropy_coef = 0.0`) and the instantaneous nearest-bullet distance shaping (`pure survival/death hazard reward`) eliminate `Pv44`'s early `u=1..10` survival drop and enable on-policy PPO to **surpass `Pv37 BEST u160`** on `final64` (`seeds 800000..800063`)?

### Goals
1. Implement isolated `qrokkun_ai/v45/` (zero modifications to `qrokkun_env/`, `qrokkun_ai/v21`–`v44/`, or archived NAS runs).
2. Bind `v45.episode.run_episode` (`shaped_reward_v45`, zero distance shaping, `-5.0` death penalty) in both parent and spawned workers via `v45/adapter.py`, verified by a worker-pool test asserting exact alive step reward `== 1/60` even when bullets are present and exact death step reward `== 1/60 - 5.0`.
3. Enforce the exact `Pv44` scientific gates:
   * `u = 0` CPU `validation16` equivalence against pinned `Pv37/evaluation-000160.json` (`74,581` frames).
   * `W = 20` iterative critic warmup (`80000..80399`) with per-update CPU pool critic sync, `actor_steps == 0`, and 0-ULP `actor_state_sha` immutability.
   * RL-only `PRIMARY BEST` selection (`u in {10, 20, ..., 1000}`, excluding unmodified `u = 0`) and `SECONDARY` `terminal u1000`, evaluated once on `final64` against pinned saved `Pv37` (no rerunning `Pv37`).

### Non-Goals & Attribution Boundaries
* **Two-change Branch-A bundle (`entropy_coef: 0.005 -> 0.0` + `clearance_shaping: 0.003 -> 0.0`):** Differences vs `Pv37` and descriptive differences vs `Pv44` are attributed to this two-change bundle together, not isolated individually.
* **Unchanged architecture, opponent, and environment:** `PlayerV35` (`344 -> 472 -> 472 -> 9/1`), `H12` top-12 clearance features, `Gv36`, and frozen stochastic `Sv24 u980` are unchanged.
* **Single `seed=17`, previously seen `common64` (`800000..800063`), no promotion:** All checkpoints remain `experimental / no-promotion`.

## 3. Exact Delta Specification vs `qrokkun_ai/v44/`

Every contract, seed window, checkpoint schema prefix (`pv45_*`), closure invariant, and optimizer accounting rule follows `qrokkun_ai/v44/` identically, with the following **exact** changes:

### 3.1 Pure Survival / Death Hazard Reward (`qrokkun_ai/v45/episode.py`)
```python
DEATH_PENALTY_V45 = 5.0

def shaped_reward_v45(env: LearnedEnv, base: float, done: bool) -> float:
    """Pure survival DT per frame minus terminal death penalty (zero distance shaping)."""
    r = float(base)  # DT = 1/60
    if done and env.dead:
        r -= DEATH_PENALTY_V45
    return r
```
* **Illustrative converged return scale (`gamma = 0.993, reward_scale = 0.2`, `λ = 1.0`):**
  * Safe steady state: `0.2 * (1/60) / (1 - 0.993) ≈ +0.4762`
  * Death frame `T - 1`: `0.2 * (1/60 - 5.0) ≈ -0.9967`
  * `1.0s` pre-death (`60` frames): `≈ -0.4918`
  * `2.0s` pre-death (`120` frames): `≈ -0.1591`
  * Actual `assemble_batch` targets remain bootstrap-dependent λ-returns (`V_old + GAE(γ=0.993, λ=0.97)`), co-converging during `W = 20` synced warmup updates.
* **Mandatory Runtime Binding (`qrokkun_ai/v45/adapter.py`):** Binds `core.run_episode = v45.episode.run_episode` and `core.source_digest = v45.fingerprint.source_digest` in both parent and every spawned worker.

### 3.2 Zero-Entropy Reverse-KL PPO Objective (`qrokkun_ai/v45/learner.py`)
* `ENTROPY_COEF = 0.0` (changed from `0.005` in `v44`), `PPO_WEIGHT = 1.0`, `KL_COEF = 0.02`, `DAGGER_WEIGHT = 0.0`.
* Per-minibatch actor loss:
  `actor_loss = ppo_weight * policy_loss + kl_coef * kl_ref - entropy_coef * entropy`
  With `entropy_coef = 0.0`, `actor_loss = 1.0 * policy_loss + 0.02 * kl_ref` (exact stationary point at `pi == pi_ref` when `policy_loss` gradient is zero; `entropy` is still logged every update for direct comparison against `Pv44`).
* All other hyperparameters unchanged from `Pv44`: `gamma = 0.993`, `lam = 0.97`, `reward_scale = 0.2`, `death_penalty = 5.0`, `distance_shaping_coef = 0.0`, `actor_lr = 1e-4`, `critic_lr = 1e-3`, `warmup_updates = 20`, `updates = 1000`, `episodes = 20`, `cap = 7200`, `epochs = 4`, `minibatch = 512`, `clip = 0.2`, `max_grad_norm = 1.0`.

### 3.3 Provenance, Closure & Evaluation (`qrokkun_ai/v45/`)
* Role: `Pv45`, package: `qrokkun_ai/v45`, schemas: `pv45_manifest_v1`, `pv45_smoke_v1`, `pv45_checkpoint_v1`, `pv45_warmup_checkpoint_v1`.
* `fingerprint.py`: hashes the 75 base closure files from `v40.fingerprint` plus `qrokkun_ai/v45/*.py` and `qrokkun_ai/v45/contract.json` (excluding `tests/` and docs; `v44` is not modified or imported as a runtime dependency except if explicitly included in `source_files()` — to keep `v45` self-contained and clean, keep `v45` independent of `v44`!).
* `contract.json` locks `distance_shaping_coef: 0.0`, `entropy_coef: 0.0`, `death_penalty: 5.0`, `gamma: 0.993`, `lam: 0.97`, `reward_scale: 0.2`, `kl_coef: 0.02`, `ppo_weight: 1.0`, `actor_lr: 0.0001`, `critic_lr: 0.001`, `warmup_updates: 20`, plus the exact `Pv37 BEST u160` reference policy & warm-start SHA-256 locks.
* **Explicit `distance_shaping_coef` Provenance Wiring:**
  * `qrokkun_ai/v45/run.py::arm_hyperparameters()` MUST include `"distance_shaping_coef": float(c["distance_shaping_coef"])`.
  * `qrokkun_ai/v45/run.py::execute()` MUST write top-level `semantic["distance_shaping_coef"] = float(contract["distance_shaping_coef"])` into `manifest.json`.
  * `qrokkun_ai/v45/final.py::closure()` MUST explicitly include `"distance_shaping_coef"` in its semantic contract check tuple (in addition to `s["hyperparameters"] == arm_hyperparameters("Pv45")`), warmup accounting (`W=20`, `80000..80399`, `actor_steps == 0`, `actor_state_sha` unchanged, `checkpoint-warmup.pt`), RL accounting (`1..1000`, `100000..119999`, `critic_total == warmup_critic_steps + rl_critic_cumulative`), RL-only `best_update in {10..1000}`, and frozen `ref_model`.
* `final.py::execute()` evaluates pure student NN (`BEST_RL` and `terminal u1000`) on `final64` (`800000..800063`) against pinned saved `Pv37` (`69.965625s` / `70.72265625s`).
* Expected GB10 wall time: **~3.5–4.5 hours** (`Pv44` took `3h29m`); supervisor hard limit 16 hours.

## 4. Verification Plan
1. Unit & integration tests (`qrokkun_ai/v45/tests/test_v45.py`, `<= 15` tests, `< 30s` single-thread CPU):
   * `shaped_reward_v45` unit check (alive with bullets == `DT`, true death == `DT - 5.0`, censored truncation == `DT`), **plus** one deterministic seeded spawned `EpisodePool` worker fixture (`torch.manual_seed(17)` for both `PlayerV35(472)` and `Spawner`, fixed seeds `[80000, 80001]`, `cap=600`) asserting **nonempty** live-bullet non-death frames (`(~ep.pad.all(axis=-1)) & (~ep.dones)`) ALL have `reward == pytest.approx(1/60)` and **nonempty** true-death terminal frames ALL have `reward[-1] == pytest.approx(1/60 - 5.0)`.
   * Stationary-point test on a fixed CPU fixture with fresh Adam: starting at `pi == pi_ref` with `ppo_weight = 0.0, kl_coef = 0.02, entropy_coef = 0.0` yields `kl_ref < 1e-6`, raw gradient max `< 1e-6` (`> 1000x` smaller than `entropy_coef = 0.005`), `ref_agreement == 1.0`, and max Adam parameter drift `< 1e-4` (reflecting float32 cancellation + Adam `eps=1e-8`, rather than impossible bitwise `0-ULP`), while the same fixture with `entropy_coef = 0.005` exhibits higher entropy and `> 3x` larger parameter drift. Exact `0-ULP` actor immutability remains strictly enforced for `warmup_critic()` where `opt_actor` is never stepped.
   * `warmup_critic()` exact `0-ULP` actor immutability + `B = 1` minibatch shape safety.
   * `closure()` RL-only BEST, `entropy_coef == 0.0` & `distance_shaping_coef == 0.0` contract checks (including an in-memory mismatch rejection test when `distance_shaping_coef != 0.0`), plus full CPU `--smoke` (`W=1, U=2, E=3, cap=180`).
2. Independent read-only code review (`delegate_task` on `gpt-6.1-sol`) + full repository regression.
3. Commit frozen `v45` code locally, commit separate `planned / not started` preregistration journal, deploy immutable `git archive` to GB10, pass GB10 CUDA `--smoke`, and launch formal `Pv45` under `v45/supervise.py`.
