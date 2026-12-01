# Pv44: Warm-Start Actor + Critic Warmup + Short-Horizon KL-Regularized PPO (`qrokkun_ai/v44`)

* **Author:** luzi82 / hms-dev-gi-argon
* **Date:** 2026-12-01
* **Status:** Approved & Implemented — EGM Spec Review (`deleg_e8ef5494`) & Code Review (`deleg_874fc1ea`) PASS

## 1. Superseded Decisions & Empirical Context

* **`Pv37m` (`e032de5`, `55b265b`):** Standard Gv36 control (`PlayerV35`, `in_dim=344`, `hidden=472`, `raw64`, `H12` top-12 clearance, frozen stochastic `Sv24 u980`, `actor_loss = 0.3 * PPO + 1.0 * (0.65 hard_ce + 0.35 soft_ce) - 0.005 * entropy`, `gamma=0.9995`, `lam=0.999`, `reward_scale=0.05`, `death=-1.0`). Selected `BEST u160` scored `69.965625s` on `final64` (`77.6885416667s` / `74,581` frames on `validation16`); `terminal u1000` scored `70.72265625s` on `final64`.
* **`Pv38 Phase 5` (`dcb3570`):** Diagnostic analytic controller showed that preventing 1-frame immediately fatal actions raises pure kinematic-teacher survival on `validation16` from `64.357s` to `79.831s` (`+15.474s`, 16/16 seeds positive, 95% CI `[+6.826, +24.848]`), indicating that ~70s is not the physical environment ceiling.
* **`Pv40 / Pv41` (`50a9a63`):** Removed teacher CE from random initialization (`u0 = 4.27s`) while retaining `gamma=0.9995, lam=0.999, death=-1.0, reward_scale=0.05`. Both arms plateaued at `~26s` (`Pv40 BEST u980 = 26.043s`, `Pv41 BEST u590 = 26.102s`, `-43.9s` vs `Pv37 BEST`). Update logs show pre-update Critic `explained_variance` against batch λ-returns remained low (`-0.09` to `+0.32`), which motivates the working hypothesis (not a standalone causal proof) that credit-assignment dilution over a long GAE horizon (`1 / (1 - 0.9995 * 0.999) ≈ 667` frames = `11.1s`) and cold-start exploration hamper teacher-free PPO.
* **`Pv42` (`8976c5f`) & `Pv43` (`e791511`):** Replaced kinematic teacher with frozen NN actors (`Pv37 BEST u160` at `69.97s` and `Pv40 BEST u980` at `26.04s`) while keeping fixed `1.0 * (0.65 hard_ce + 0.35 soft_ce) + 0.3 * PPO`. Students matched their respective teachers without statistically proven improvement (`Pv42 BEST = 71.23s`, `+1.27s`, CI `[-3.00, +5.41]`; `Pv43 BEST = 26.33s`, `+0.28s`, CI `[-2.62, +3.19]`). In `Pv37` and `Pv42`, `expert_agreement` climbed to `96.6%–97.0%` and clipped `policy_loss` remained positive (`+0.002` to `+0.068`); while clipped `policy_loss` alone does not prove gradient dominance without per-term gradient-norm measurement, the combined pattern motivates the hypothesis that unannealed `1.0 * CE` anchors the student tightly to the teacher.
* **`Pv44` Decision (Proposed):** Test the previously unexplored quadrant — **warm-starting the actor from `Pv37 BEST u160`, removing all teacher CE (`dagger_weight = 0`), warming up a fresh critic iteratively under a short bullet-hell credit horizon, and fine-tuning with full-strength PPO + a weak reverse KL anchor `KL(pi || pi_ref)`**. All historical `v21`–`v43` code, contracts, and NAS runs remain strictly untouched.

## 2. Scientific Question, Goals & Non-Goals

### Scientific Question
Starting from a converged 70s actor (`Pv37 BEST u160`) on normal `Gv36` against frozen stochastic `Sv24 u980`, does removing static teacher CE (`hard_ce` / `soft_ce`), warming up a fresh critic over `W = 20` frozen-actor updates under short-horizon hazard returns (`gamma=0.993, lam=0.97, death=-5.0, reward_scale=0.2`), and running 1,000 updates (`20,000` episodes) of KL-regularized PPO (`1.0 * PPO + 0.02 * KL(pi || pi_ref) - 0.005 * entropy`, `actor_lr=1e-4`) yield a pure student policy that **surpasses `Pv37 BEST u160`** on the matched `final64` window (`seeds 800000..800063`)?

### Goals
1. Implement an isolated, contract-verified `qrokkun_ai/v44/` package reusing `PlayerV35`, `Gv36`, `Sv24 u980`, `v31` hoisted single-stream CUDA backend, `v39` owned-group watchdog, and pinned `Pv37` control verification (`v40/protocol.py` invariants).
2. Enforce strict causal/provenance hygiene:
   * Exact pre-optimization `u0` validation16 match against pinned `Pv37/evaluation-000160.json` (`74,581` frames) in formal mode.
   * Disjoint frozen-actor critic warmup (`W = 20` updates, `seeds 80000..80399`) with **per-warmup-update CPU pool critic synchronization** and bit-exact actor immutability verification (`actor_state_sha` unchanged, `actor_steps == 0`).
   * Explicit RL-updated `PRIMARY` selection (`u in {10, 20, ..., 1000}`, excluding unmodified `u=0`) and `SECONDARY` terminal (`u=1000`), evaluated once on `final64` against pinned `Pv37` results (no rerunning `Pv37`).
3. Log consistent mechanistic diagnostics every update (`policy_loss`, `value_loss`, `kl_ref`, `approx_kl`, `entropy`, `ref_agreement`, `explained_variance`, `warmup.jsonl`).

### Non-Goals & Attribution Boundaries
* **Integrated bundle (not a single-knob ablation):** `Pv44` intentionally bundles (1) actor warm-start + iterative fresh critic warmup, (2) removing `1.0 * CE` in favor of `1.0 * PPO + 0.02 * KL(pi || pi_ref)` at `actor_lr=1e-4`, and (3) short-horizon GAE + stronger death penalty (`gamma=0.993, lam=0.97, death=-5.0, reward_scale=0.2`). Any gain or regression is attributed to the bundle as a whole; single-factor ablations are deferred to follow-up versions if `Pv44` shows signal.
* **No architecture, observation, opponent, or environment changes:** `PlayerV35` (`344 -> 472 -> 472 -> 9/1`), `H12` clearance, `Gv36`, and frozen `Sv24 u980` are untouched.
* **No automatic promotion or fresh heldout claims:** Single training `seed=17` and previously seen `common64` (`800000..800063`) remain descriptive/experimental (`no-promotion`).
* **Not compute-matched to `Pv37` from scratch:** `Pv44` inherits `Pv37 u160` (3,200 prior episodes) plus `400` critic-warmup episodes plus `20,000` RL episodes; all lifetime costs are accounted separately.

## 3. Mathematical Specification

### 3.1 Model Initialization & Frozen Reference Policy
* **Student network `p` (`PlayerV35(hidden=472)`):**
  * **Actor (`policy_body.*`, `policy_head.*` — 6 tensors):** Copied strictly from verified local copy of `Pv37/checkpoint-000160.pt` (`file_sha = 7ecc14c2b23732826e0ce8bd8b108f35aef5558c7d6a4ed4f1f9f6db3b96a587`, full `state_sha = 868dd720d3180b51303b7467947a90482f420a0d5bf17f75dd7c81e96ce2270a`).
  * **Critic (`value_body.*`, `value_head.*` — 6 tensors):** Freshly initialized from `random_player()` (the exact deterministic `seed=17` `PlayerV35` untrained embedding used in `Pv37`/`Pv40`/`Pv42`/`Pv43`, `u0` critic tensors only), discarding `Pv37 u160`'s old `gamma=0.9995` critic so no stale return-scale bias enters GAE.
  * `u0` records `initial_actor_state_sha` (SHA-256 over the 6 sorted actor tensors matching `Pv37 u160` actor), `initial_critic_state_sha` (SHA-256 over the 6 sorted critic tensors matching `random_player()` critic), and composite `initial_player_state_sha` (all 12 tensors).
* **Frozen Reference Policy `ref_model` (`PlayerV35(hidden=472)`):**
  * Loaded strictly from the same verified `Pv37/checkpoint-000160.pt`, set `requires_grad_(False)` and `.eval()`.
  * Verified unchanged (`state_sha`, `training == False`, zero gradients) at closure.
* **Optimizers:**
  * `opt_actor = torch.optim.Adam(p.actor_parameters(), lr=1e-4, eps=1e-8)` (fresh, empty state)
  * `opt_critic = torch.optim.Adam(p.critic_parameters(), lr=1e-3, eps=1e-8)` (fresh, empty state)

### 3.2 Reward & Short-Horizon Credit Assignment
* **Per-step reward (`shaped_reward_v44` in `qrokkun_ai/v44/episode.py`):**
  ```python
  r = float(base)  # DT = 1/60
  if env.bullets:
      d2 = min((b.x - env.px) ** 2 + (b.y - env.py) ** 2 for b in env.bullets)
      r += 0.003 * min(math.sqrt(d2) / 80.0, 1.0)
  if done and env.dead:
      r -= 5.0  # strengthened from -1.0 in v21..v43
  ```
  * **Mandatory Runtime Binding:** `qrokkun_ai/v44/adapter.py` MUST override `core.run_episode = qrokkun_ai.v44.episode.run_episode` inside `runtime()` for **both** the parent process and every spawned worker process (never inheriting `v40.episode.run_episode` which calls `v21.shaped_reward_v21`).
* **GAE & λ-Return Targets (`assemble_batch` in `qrokkun_ai/v44/learner.py`):**
  * `gamma = 0.993` (effective discounted horizon `1 / (1 - 0.993) ≈ 142.9 frames = 2.38s`)
  * `lam = 0.97` (`gamma * lam = 0.96321`, GAE decay half-life `≈ 18.5 frames = 0.31s`, `10.5%` weight at `1.0s`, `1.1%` at `2.0s`)
  * `reward_scale = 0.2`
  * Exact backward recursion (preserving `v40/learner.py:36–52`):
    * `rews[t] = float(ep.rewards[t]) * reward_scale`
    * `tail_val = float(ep.bootstrap_value) if ep.truncated else 0.0` (true deaths set `mask = 0.0` and `tail_val = 0.0`)
    * `delta_t = rews[t] + gamma * vals[t + 1] * mask - vals[t]`
    * `adv_t = delta_t + gamma * lam * mask * adv_{t+1}`
    * `returns = adv + vals[:-1]` (bootstrap-dependent λ-return `V_old + GAE(γ, λ)`)
  * **Illustrative Scale Clarification:** Under a **converged** value function (or pure Monte Carlo `λ = 1.0`, assuming mean alive step `r_alive ≈ 0.0185`), the discounted return is `≈ -0.996` at death, `≈ -0.474` at `1.0s` pre-death, `≈ -0.129` at `2.0s`, `≈ +0.246` at `4.0s`, and `≈ +0.529` in safe steady state. During early warmup when `V_old ≈ 0`, λ-return targets start attenuated because `λ = 0.97 < 1.0` bootstraps from `V_old`; across iterative synced warmup updates (`w = 1..20`), `V_old` and λ-returns co-converge toward the true discounted value scale (note that `PlayerV35`'s `value_body` uses `Tanh` hidden layers with an unbounded `Linear` `value_head`).
  * Advantages standardized over the full update batch: `advantages = (raw_adv - raw_adv.mean()) / (raw_adv.std(unbiased=False) + 1e-8)`.

### 3.3 Phase 1: Iterative Frozen-Actor Critic Warmup (`W = 20` updates; `smoke: W = 1`)
* Runs **after** `u0` CPU validation16 gate and CUDA initialization, **before** RL update `u = 1`.
* **Disjoint Warmup Seeds:** For warmup step `w in 1..W`, episodes use contiguous seeds `80000 + (w - 1) * episodes .. 80000 + w * episodes - 1` (`80000..80399` formal `W=20, E=20`; `80000..80002` smoke `W=1, E=3`; disjoint from training `100000..119999`, validation `600000..600015`, final `800000..800063`).
* **Iterative Policy Evaluation Loop (Per Warmup Update `w = 1..W`):**
  1. Collect `episodes` trajectories via `pool.collect(warmup_seeds(w), cap, validation=False)` using current synced CPU weights (frozen actor + latest critic; stochastic `P_offset = 26000000`, `S_train_offset = 25000000`).
  2. Assemble batch via `learner.assemble_batch(trajs, p, device)` using the `Pv44` constants (`gamma=0.993, lam=0.97, reward_scale=0.2`).
  3. Run `learner.warmup_critic(p, opt_critic, batch, generator=warmup_gen, stop_check=stopped)`:
     * Temporarily verify/enforce actor parameters have `requires_grad = False` (restored in `finally`).
     * Hoist `all_feat = p.features(player, bullets, pad)` once under `torch.no_grad()`.
     * Run `PPO_EPOCHS = 4`, `minibatch = 512` (including final partial minibatch even if `B == 1`; exact step count `expected_steps(n_samples) = 4 * ((n_samples + 511) // 512)`).
     * **Explicit 1D shape contract:** `v_pred = p.value_head(p.value_body(feat)).squeeze(-1)` (shape `[B]`, matching `returns[mb]` shape `[B]`, preventing `[B, 1]` vs `[B]` broadcasting).
     * `value_loss = F.mse_loss(v_pred, returns[mb])`, `opt_critic.zero_grad()`, `value_loss.backward()`, `clip_grad_norm_(critic_params, 1.0, error_if_nonfinite=False)`, `opt_critic.step()`, deferred non-finite flag + `finite(p.state_dict())`.
     * `opt_actor` is NEVER passed or stepped (`adam_steps(opt_actor) == 0`).
  4. **Mandatory Per-Warmup CPU Pool Synchronization:** Immediately after each warmup update `w`, call `pool.sync_weights({k: v.detach().cpu() for k, v in p.state_dict().items()}, policy_version=w, stop_check=stopped)` so warmup update `w + 1` (and RL update `u = 1` after `w = W`) collects rollout `values` and `bootstrap_value` from the **updated critic** rather than stale initial critic weights! (RL updates then use `policy_version = W + u` so worker sync versions remain strictly monotonic across the run.)
  5. Append warmup row to `warmup.jsonl`: `warmup_update`, `seeds`, `episodes`, `frames`, `expected_critic_steps`, `critic_delta`, `critic_cumulative`, `actor_steps` (must be `0`), `actor_state_sha` (must equal `initial_actor_state_sha`), `timings` (`rollout_s`, `batch_s`, `warmup_s`), and `metrics` (`value_loss`, `explained_variance`, `n_samples`, `return_mean`, `return_std`, `value_mean`, `value_std`).
* **Post-Warmup Integrity Gate & Transition to RL:**
  * Assert `actor_state_sha(p) == initial_actor_state_sha` (0-ULP identical), `adam_steps(opt_actor) == 0`, `adam_steps(opt_critic) == sum(expected_critic_steps)`, and `critic_state_sha(p) != initial_critic_state_sha` (critic actually moved and is finite).
  * Save `checkpoint-warmup.pt` (recording `state_sha`, `actor_state_sha`, `critic_state_sha`, `warmup_updates = W`, `warmup_critic_steps`, model and optimizer states).
  * Reset `random.seed(17)`, `np.random.seed(17)`, `torch.manual_seed(17)`, and RL permutation generator `gen = torch.Generator(device=device).manual_seed(core.PERM_BASE + 17)` (`27000017`) immediately before RL update `u = 1`.
  * `opt_critic` retains its warmed Adam moments into `u = 1`; `warmup_critic_steps` is recorded separately from `rl_critic_cumulative` so `critic_total == warmup_critic_steps + rl_critic_cumulative`.

### 3.4 Phase 2: Short-Horizon KL-Regularized PPO (`U = 1000`, `E = 20`; `smoke: U = 2, E = 3`)
* **Training Seeds:** `100000 + (u - 1) * episodes .. 100000 + u * episodes - 1` (`100000..119999` formal `U=1000, E=20`; `100000..100005` smoke `U=2, E=3`).
* **Hoisted Pre-Epoch Computation (`torch.no_grad()`):**
  * `all_feat = net.features(player, bullets, pad)` (parameter-free, identical for `net` and `ref_model`)
  * `ref_logits = ref_model.policy_head(ref_model.policy_body(all_feat))`
  * `all_ref_log_probs = F.log_softmax(ref_logits, dim=-1)`
  * `all_ref_actions = ref_logits.argmax(dim=-1)` (diagnostic `ref_agreement` only)
* **Per-Minibatch Objective (`PPO_EPOCHS = 4`, `minibatch = 512`, `PPO_CLIP = 0.2`, `PPO_MAX_GRAD_NORM = 1.0`):**
  * `logits = net.policy_head(net.policy_body(feat))`
  * `log_probs = F.log_softmax(logits, dim=-1)`
  * `probs = log_probs.exp()`
  * `log_prob = log_probs.gather(-1, actions[mb].unsqueeze(-1)).squeeze(-1)`
  * `ratio = torch.exp(log_prob - old_lp[mb])`
  * `policy_loss = -torch.min(ratio * adv, torch.clamp(ratio, 0.8, 1.2) * adv).mean()`
  * `entropy = -(probs * log_probs).sum(dim=-1).mean()`
  * `kl_ref = (probs * (log_probs - all_ref_log_probs[mb])).sum(dim=-1).mean()` (exact discrete reverse KL `D_KL(pi || pi_ref) >= 0`; vanishes with zero gradient when `pi == pi_ref`)
  * **`actor_loss = 1.0 * policy_loss + 0.02 * kl_ref - 0.005 * entropy`**
  * **`v_pred = net.value_head(net.value_body(feat)).squeeze(-1)`** (shape `[B]`)
  * **`value_loss = F.mse_loss(v_pred, returns[mb])`**
  * Independent backward/clip/step for `opt_actor` and `opt_critic` (zero shared parameters), using `v31`'s single-stream deferred host-GPU sync (`nonfinite_flag` + `finite(net.state_dict())` + `float64` device sums).
* **Exact Metric Calculation Contracts (preserving `v31/core.py` conventions):**
  * All per-minibatch averages (`policy_loss`, `value_loss`, `kl_ref`, `entropy`, `approx_kl`) are sample-count-weighted (`sum(metric * bs) / seen`, where `seen = PPO_EPOCHS * n_samples`):
    * `approx_kl`: `(old_lp[mb] - log_prob).mean()` weighted by `bs` (exact `v31/core.py:1066` estimator).
    * `kl_ref`: `(probs * (log_probs - all_ref_log_probs[mb])).sum(dim=-1).mean()` weighted by `bs`.
    * `entropy`: `-(probs * log_probs).sum(dim=-1).mean()` weighted by `bs`.
    * `ref_agreement`: `(logits.argmax(dim=-1) == all_ref_actions[mb]).float().sum() / seen` (argmax agreement, matching `v31/core.py:1067`).
    * `explained_variance`: `float(1.0 - torch.var(returns - old_values) / (torch.var(returns) + 1e-8))` computed once on pre-update rollout `old_values` vs batch λ-returns `returns` (exact `v31/core.py:1082–1083` definition; measures value fit to bootstrap λ-returns, not standalone multi-second survival accuracy).
  * Step accounting per RL update `u`: `expected_steps = 4 * ((n_samples + 511) // 512)`, checking `ordinary_actor_delta == expected_steps`, `ordinary_critic_delta == expected_steps`, `actor_total == ordinary_actor_cumulative`, and `critic_total == warmup_critic_steps + ordinary_critic_cumulative`.

## 4. Validation, Selection, Closure & Paired Final Evaluation Contract

* **Checkpoint & Validation Schedule (`validation16`, `seeds 600000..600015`, `P argmax`, `S stochastic offset 24000000`, `cap 7200`):**
  * **Formal:** `u in {0, 10, 20, ..., 1000}` (`101` checkpoints & `101` evaluations; plus separate `checkpoint-warmup.pt`).
  * **Smoke (`--smoke`):** `W = 1, U = 2, E = 3, cap = 180, nval = 2, cadence = 1` ➔ checkpoints & evaluations at `u in {0, 1, 2}` (plus `checkpoint-warmup.pt`); formal 7,200-frame `u0` equivalence gate is skipped in smoke.
  * **`u = 0` Equivalence Gate (Formal Only):** Before warmup and before CUDA init, `evaluation-000000.json` MUST match pinned `Pv37/evaluation-000160.json` (`seed`, `frames`, `death`, `censored` identical across all 16 episodes; `total_frames == 74581`).
  * **`PRIMARY` BEST Selection (`best.json`):** Selected strictly among **RL-updated checkpoints** (`u in {10, 20, ..., 1000}` formal; `u in {1, 2}` smoke) by strictly greater integer `total_frames` (ties keep earliest). `best.json` is written once the first RL boundary completes (never selecting unmodified `u = 0`).
  * **`SECONDARY` Terminal (`terminal.json`):** `u = 1000` (smoke: `u = 2`).
* **Formal `v44` Closure Contract (`qrokkun_ai/v44/final.py::closure`):**
  Extends `v42/final.py` with explicit checks for every new `Pv44` invariant:
  1. Verifies `manifest.json`, `closed.json`, `status.json`, `source.tar`, `source_tree_sha`, `workers.json`, `ref_model` identity & `ref_frozen_verified == True`, and `Pv44` hyperparameters (`ppo=1.0`, `kl_ref=0.02`, `entropy=0.005`, `dagger=0.0`, `gamma=0.993`, `lam=0.97`, `death_penalty=5.0`, `reward_scale=0.2`, `actor_lr=1e-4`, `critic_lr=1e-3`, `warmup_updates=20`).
  2. **Warmup closure:** Parses `warmup.jsonl` and requires `warmup_update == [1..20]`, exact disjoint seeds `80000..80399`, `frames == sum(ep.frames)`, `actor_steps == 0`, `actor_state_sha == initial_actor_state_sha`, `critic_delta == 4 * ((frames + 511) // 512)`, valid episode records, and `checkpoint-warmup.pt` file SHA matching `closed.json['warmup_checkpoint_sha']`.
  3. **RL closure & optimizer reconciliation:** Parses `updates.jsonl` (`1..1000`), verifies seeds `100000..119999`, frame counts, `ordinary_actor_delta == ordinary_critic_delta == 4 * ((frames + 511) // 512)`, `actor_total == ordinary_actor_cumulative`, and `critic_total == closed['warmup_critic_steps'] + ordinary_critic_cumulative`.
  4. **RL-only BEST verification:** Recomputes `totals` for `u in {10, 20, ..., 1000}` (explicitly excluding `u = 0`) and asserts `max(totals, key=lambda x: x[1])[0] == closed['best_update']` and matches `best.json`. Also verifies `evaluation-000000.json` exists and satisfies `validation16` coverage.
* **Once-Only Paired Final Evaluation (`final.py`, `seeds 800000..800063`, `P argmax`, `S stochastic offset 24000000`, `cap 7200`):**
  * Pure student NN only (`ref_model` is not loaded or invoked during final evaluation).
  * Reuses pinned saved `Pv37` control (`runs/20261117-0827-pv37-pv38-gv36-death-search-u1000/Pv37`) without rerunning `Pv37`:
    * `PRIMARY`: `Pv44 BEST_RL` minus `Pv37 BEST u160` (`69.965625s`), paired bootstrap 95% CI (`seed=17, 10000 draws`).
    * `SECONDARY`: `Pv44 terminal u1000` minus `Pv37 terminal u1000` (`70.72265625s`), paired bootstrap 95% CI (`seed=17, 10000 draws`).
  * If `BEST_RL == terminal`, evaluates once (64 episodes) and reuses identically; otherwise evaluates both (`128` episodes).

## 5. Module Layout (`qrokkun_ai/v44/`) & Operational Boundaries

* New files strictly isolated under `qrokkun_ai/v44/`:
  * `__init__.py`, `contract.json`, `fingerprint.py`, `roles.py`, `protocol.py`, `reference.py` (loads/verifies `Pv37 BEST u160` warm-start & frozen `ref_model`, computes actor/critic/full state SHAs), `episode.py` (`shaped_reward_v44` + `run_episode`), `adapter.py` (binds `v44.episode.run_episode` in parent & workers), `learner.py` (`assemble_batch`, `warmup_critic`, `train`), `run.py`, `final.py`, `supervise.py`, `README.md`, and `tests/{__init__.py,test_v44.py}`.
* **Fingerprint (`fingerprint.py`):** Hashes the 75 base closure files from `v40.fingerprint` plus `qrokkun_ai/v44/*.py` and `qrokkun_ai/v44/contract.json` (excluding `tests/` and docs per `AGENTS.md` §2.5).
* **Safety & Runtime Budget on GB10:**
  * Expected wall time: `W=20` warmup (~5 min) + `U=1000` RL (~4.0–4.7 hr depending on survival gain) + `final64` (~1 min) ≈ **4.5–5.0 hours**.
  * Hard supervisor watchdog: `16h` safety max (`15h` train cutoff, `1h` final, `120s` cleanup reserve), `STOP` file polling, `cuda_idle` preflight, owned-group reaping (`v39/supervise.py`).

## 6. Verification & Acceptance Plan (Before Launch)

1. **Unit & Contract Tests (`qrokkun_ai/v44/tests/test_v44.py`, `<= 30` tests, `< 30s` single-thread CPU per `AGENTS.md` §2.2):**
   * `shaped_reward_v44` alive vs death (`-5.0`) vs censored truncation (`0` death penalty), **plus** one `EpisodePool`-collected death trajectory verifying that spawned workers actually execute `shaped_reward_v44` (`reward[-1] < -4.0`).
   * `assemble_batch` short-horizon GAE math (`gamma=0.993, lam=0.97, reward_scale=0.2`) and truncation bootstrap parity.
   * `warmup_critic()` exact actor immutability (`actor_state_sha` 0-ULP unchanged, `adam_steps(opt_actor) == 0`, critic weights updated, `B == 1` partial minibatch shape `[1]` non-broadcasting, finite).
   * `train()` reverse KL properties: `kl_ref == 0.0` at `pi == pi_ref`, `kl_ref > 0` when diverged, gradient flows to `actor_params` only, `ref_model` untouched, non-finite detection raises `FloatingPointError`.
   * `BEST_RL` selection & `closure()` validation: excludes `u = 0` even when `u = 0` has higher `total_frames`, verifies warmup seed/step/actor-immutability checks and `critic_total == warmup_critic_steps + rl_critic_cumulative`.
   * End-to-end CPU `--smoke` (`W=1, U=2, E=3, cap=180`) + `supervise` stop-file handling.
2. **Independent Read-Only Code Review (`codex exec --model gpt-6.1-sol`)** against `AGENTS.md` §2 and this spec.
3. **Commit frozen `v44` code**, then commit separate `planned / not started` preregistration journal, deploy immutable archive to GB10, run nonformal CUDA `--smoke` gate, and upon PASS launch formal `Pv44` under `v44/supervise.py`.

## 7. Post-Run Diagnostic Interpretation (Hypotheses, Not Standalone Proofs)

Logged metrics narrow follow-up hypotheses without claiming causal proof from observational logs alone:
* **Early survival collapse (`u = 10..50` drops well below 70s):** Inspect `warmup.jsonl` `value_loss` / `explained_variance` / `value_mean` and early `approx_kl` / `kl_ref`; sharp `approx_kl` spikes suggest testing lower `actor_lr` or fewer `PPO_EPOCHS`.
* **Policy barely moves (`ref_agreement > 96%`, `kl_ref < 0.01`, survival ≈ 70s):** Suggests `kl_coef = 0.02` or `actor_lr = 1e-4` may be overly conservative; motivates testing smaller `kl_coef` (e.g., `0.005` or `0.0`).
* **Policy moves substantially (`ref_agreement < 90%`, `kl_ref > 0.15`) yet survival fails to improve:** Cannot by itself isolate representation vs reward-objective mismatch vs exploration; motivates targeted follow-up ablations or Experiment 2 (Set/Attention + multi-horizon `H1/H3/H6/H12` + Expert Iteration).
