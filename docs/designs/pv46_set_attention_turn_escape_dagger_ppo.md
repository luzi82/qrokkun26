# Pv46 Design Specification: Set-Attention Multi-Horizon Pure NN (`PlayerV46`) + 106s Hierarchical Turn-Escape Teacher (`Branch B`)

* **Status:** Approved & Implemented — 3-Way EGM Goldfish Spec Review (`deleg_f75d29e6`) & Codex (`gpt-6.1-sol`) Code Review PASS
* **Supersedes / Follows:** Follows completed Branch A (`Pv44` `66.29s`, `Pv45` `64.40s` BEST / `67.04s` terminal vs `Pv37 BEST u160` `69.97s`), which ruled out pure on-policy PPO tuning (`entropy_coef`, `distance_shaping_coef`, `gamma/lam`, critic warmup) on `PlayerV35` as sufficient to surpass the `70s` teacher ceiling.
* **Target Package:** `qrokkun_ai/v46/` (create-only, fully independent of `v44` and `v45`; zero modifications to `qrokkun_env/` or `qrokkun_ai/v21..v45`).

---

## 1. Motivation & Pre-Design Empirical Spike

Across `Pv37`–`Pv45`, every pure-NN agent on `PlayerV35` (flat 344-dim MLP with single `H12 / top_k=12` clearance) plateaued near `~70s` (`Pv37 BEST u160 = 69.97s`), while Branch A (`Pv44/45`) showed that removing CE and tuning pure on-policy PPO settles lower (`64–67s`) because `20` sparse death outcomes per `~70,000` frames provide far noisier credit assignment than dense kinematic supervision.

A pre-design read-only CPU benchmark on `validation16` (`600000..600015`, frozen `Sv24 u980` stochastic offset `24000000`, `Gv36` via `v37.world.LearnedEnv`, `cap = 7200`, using **standard unfiltered `encode_obs_v21` observations `(player[6], bullets[64,4], pad[64])`** with zero environment changes and zero future-Spawner peeking) measured:

* Old `v21` straight-line `H12 / top_k=12` teacher: **`70.90s`** (`min = 33.43s`, `0/16` censored)
* `Phase 5` imminent-safe `H1+H12 / top_k=12` teacher: **`91.14s`** (`min = 61.32s`, `1/16` censored; triggers on `0.023%` of frames)
* **New `teacher_v46` (Hierarchical `H12 / top_k=64` + 2-Stage Turn-Escape `d1=3, d2=15` fallback with `H1>0` dominance, `bullet_r=2.6`)**: **`106.33s`** (`min = 81.60s`, **`7/16` full 120s survival**, **`3.07%` trigger rate — 133x denser** than `Phase 5`).

**Attribution Boundary:** `Pv46` is explicitly a **joint Branch B capability bundle** combining (1) a permutation-invariant Set/Attention + multi-horizon shared-action-scorer pure NN (`PlayerV46`), (2) the `106.33s` observation-space hierarchical turn-escape teacher (`teacher_v46`), (3) `5x` update-normalized critical-state teacher weighting, and (4) short-horizon pure-hazard auxiliary PPO (`gamma=0.993, lam=0.97, death=-5.0, reward_scale=0.2`). It does **not** claim single-factor causal attribution across these four components; single training seed `17`, seen `final64` window, no automatic promotion.

---

## 2. Observation Contract & `PlayerV46` Pure-NN Architecture (`qrokkun_ai/v46/model.py`)

### 2.1 Observation & Environment Contract
* `v46/episode.py::run_episode` explicitly uses **`qrokkun_ai.v37.world.LearnedEnv`** (`Gv36` physics) and **standard unfiltered `qrokkun_ai.v21.obs_v21.encode_obs_v21`** (`player [6]`, `bullets [64, 4]`, `pad [64]` bool where `True` = empty slot), intentionally NOT inheriting `v35/v40`'s harmless-bullet filter so observations match the `106.33s` spike identically.
* Inference is **100% pure neural network (`argmax` over 9 policy logits)** — zero teacher calls, zero search, zero safety overrides, and zero action masking at validation or `final64`.

### 2.2 Parameter-Free Deterministic Precomputed Inputs (`torch.no_grad()`, safe to hoist)
`PlayerV46.precompute_inputs(player, bullets, pad) -> (b_tok [N, 64, 8], act_feat [N, 9, 11])`:
1. **8D Physics Per-Bullet Tokens (`b_tok [N, 64, 8]`)**:
   With `rx = bullets[:,:,0] * FIELD_W`, `ry = bullets[:,:,1] * FIELD_H`, `vx = bullets[:,:,2] * 200.0`, `vy = bullets[:,:,3] * 200.0`:
   * `dist = torch.hypot(rx, ry)`
   * `closing = -(rx * vx + ry * vy) / (dist * 200.0 + 1e-6)`
   * `t_cpa = clamp(-(rx * vx + ry * vy) / (vx*vx + vy*vy + 1e-2), 0.0, 0.5)`
   * `d_cpa = torch.hypot(rx + vx * t_cpa, ry + vy * t_cpa)`
   * Token: `[dx, dy, vx_norm, vy_norm, clamp(dist/200, 0, 2), clamp(closing, -2, 2), t_cpa * 2.0, clamp(d_cpa/100, 0, 2)]`, multiplied by `(~pad).unsqueeze(-1)` so padded slots are exact `0.0`.
2. **11D Per-Action Multi-Horizon Observation-Space Kinematic Forecast (`act_feat [N, 9, 11]`)**:
   Standard v21-style float32 observation-space forecast (NOT claiming exact `Gv36` integer-lattice reconstruction or `moved`-flag/spawner forecasting) stepping `t = 1..12` frames over all `64` live bullets (`hit_r = PLAYER_RADIUS + 2.6 = 6.6`, player clamped to `[x_min, x_max] × [y_min, y_max]`, bullets stepped linearly by `v * DT`, distance via `torch.hypot`):
   * `cl_H1, cl_H3, cl_H6, cl_H12`: `clamp(min_clear_H, -10.0, 30.0) / 15.0` (4 dims)
   * `safe_H1 = (min_clear_1 > 0.0)`, `safe_H3 = (min_clear_3 > 0.0)`, `safe_H6 = (min_clear_6 >= 1.0)`, `safe_H12 = (min_clear_12 >= 2.0)` (4 dims, float32)
   * `ttc_norm = ttc / 12.0` where `ttc ∈ {0..12}` is the first frame `step - 1` with `step_min <= 0.0` (`12.0` if safe all 12 frames) (1 dim)
   * `center_dot = -(nx * ux + ny * uy)` (1 dim)
   * `wall_dist_6 = min(px6 - x_min, x_max - px6, py6 - y_min, y_max - py6) / 100.0` after 6 clamped steps of action `a` (1 dim).

### 2.3 Fully Decoupled Actor & Critic Networks (Recomputed With Gradients Inside Every Minibatch)
**Critical Learner Rule:** `precompute_inputs()` contains ONLY parameter-free tensors; **learned bullet encoders and attention pooling MUST NEVER be hoisted under `no_grad()`** — they run inside `forward_from_precomputed(player, b_tok, pad, act_feat)` on every minibatch with full autograd enabled.

* **BulletSetEncoder** (instantiated independently as `self.policy_b_enc`/`self.policy_b_attn` and `self.value_b_enc`/`self.value_b_attn`):
  * `b_enc`: `Linear(8, 64) -> SiLU -> Linear(64, 64) -> SiLU` (shared weights across all 64 bullet slots -> exact permutation invariance).
  * `b_attn`: `Linear(64, 2)` (2 attention heads).
  * Masked pooling over `live = ~pad`: `b_max` (`[N, 64]`, exact `0.0` when `~live.any()`) concatenated with 2-head masked softmax `b_att` (`[N, 128]`, exact `0.0` when `~live.any()`) -> `b_pool [N, 192]`.
  * For `N == 1` CPU rollout efficiency, compacting `live[0]` indices before `b_enc` & kinematics is permitted and verified identical (`max_abs_diff < 1e-5`) to the padded batched path for arbitrary live counts including `0` live bullets.
* **Actor (`actor_parameters()` = ALL parameters of `policy_b_enc`, `policy_b_attn`, `policy_global`, `policy_action_scorer`)**:
  * `policy_global`: `Linear(6 + 192 + 99, 256) -> SiLU -> Linear(256, 256) -> SiLU` (`in_dim = 297`)
  * `policy_action_scorer`: shared MLP over all 9 actions `[g_ctx (256), act_feat[a] (11), one_hot[a] (9)]` (`276` dims) -> `Linear(276, 128) -> SiLU -> Linear(128, 1)` -> `[N, 9]` logits (`~183K` params).
* **Critic (`critic_parameters()` = ALL parameters of `value_b_enc`, `value_b_attn`, `value_body`, `value_head`)**:
  * `value_body`: `Linear(297, 256) -> SiLU -> Linear(256, 256) -> SiLU`
  * `value_head`: `Linear(256, 1) -> squeeze(-1)` (`~147K` params).
* **Parameter Ownership Invariant (tested):** `set(actor_parameters()) & set(critic_parameters()) == set()` AND `len(actor_parameters()) + len(critic_parameters()) == len(list(net.parameters()))`.
* **API & Metadata Contract:**
  * `forward_policy(player, bullets, pad) -> Categorical(logits=...)` (compatible with `argmax_action_v21` and validation `.logits`), `forward_value(...) -> Tensor[N]`, `forward(...) -> (Categorical, Tensor[N])`, plus `forward_from_precomputed(player, b_tok, pad, act_feat) -> (Categorical, Tensor[N])`.
  * `architecture_metadata()` returns dict containing: `architecture = "player_v46_set_attn_multihorizon_decoupled"`, `architecture_version = 1`, `actions = list(ACTIONS)`, `n_actions = 9`, `player_feat = 6`, `obs_bullet_feat = 4`, `bullet_token_dim = 8`, `action_feat_dim = 11`, `max_bullets = 64`, `horizons = [1, 3, 6, 12]`, `bullet_embed_dim = 64`, `attn_heads = 2`, `hidden = 256`, `action_hidden = 128`, `param_count`.
  * `from_metadata(metadata)` constructs `PlayerV46` and requires exact dict equality (`metadata == net.architecture_metadata()`).
  * State hashing strictly uses canonical `qrokkun_ai.v21.agents.player_v21.state_dict_sha256(state_dict)`.
* **Deterministic Initialization (`v46/initialization.py::random_player_v46(seed=17)`)**:
  * Runs inside `with torch.random.fork_rng(devices=[]): torch.manual_seed(seed); return PlayerV46()`, guaranteeing identical weights independent of prior global RNG state; used by both `v46/run.py` and `v46/final.py` pool template construction. The resulting `initial_player_state_sha` is computed and locked in `v46/contract.json` before `CODE_COMMIT`.

---

## 3. Exact Hierarchical Turn-Escape Teacher (`qrokkun_ai/v46/teacher.py`)

Pure batched PyTorch `compute_teacher_v46(player, bullets, pad) -> (hard_targets[N], soft_logits[N, 9], is_critical[N])` using v21-style observation-space kinematics (`hit_r = PLAYER_RADIUS + 2.6 = 6.6`, all 64 live bullets, `torch.hypot`, float32):

1. **H1 & H12 Straight-Line Scan (`step = 1..12`)**:
   * Starting from `px = px0`, `py = py0`, `min_c12 = 999.0`, `h1_c = 999.0`: if all bullets are padded (`~live.any()`), `min_c12 = 999.0`, `h1_c = 999.0`. Otherwise step player (clamped) and bullets (`b += v * DT`), `sm = min_live(hypot(bx - px, by - py) - 6.6)`, save `h1_c = sm` at `step == 1`, update `min_c12 = min(min_c12, sm)`.
   * `center_pull = -(player[:, 0:1] * ux + player[:, 1:2] * uy) * 1.5`
   * `base = center_pull + clamp(min_c12, -10.0, 28.0) * 0.25`
   * `safe12 = (min_c12 >= 2.0)`, `is_critical = ~safe12.any(dim=-1)`.
2. **Normal Rows (`~is_critical`, including 0-bullet states)**:
   * `hard_targets = argmax(where(safe12, base, -1e9), dim=-1)` (lowest action index `0..8` on exact tie)
   * `soft_logits = base - 8.0 * clamp(2.0 - min_c12, min=0.0)` (no H1 hard-mask on normal rows — H1 hard-masking applies specifically to critical rows).
3. **Critical Rows (`is_critical == True`, computed ONLY on `crit_idx = is_critical.nonzero()` subset)**:
   * **Stage 1 (`step = 1..3`, `M × 9` states):**
     Initialize `px1 = px0`, `py1 = py0`, `bx = bx0`, `by = by0`, `min_c1 = 999.0`, `ttc1 = 3.0`, `alive1 = True`.
     For `step in 1, 2, 3`:
     * Advance `px1, py1` (clamped) by `a1` velocities and `bx, by` by bullet velocities.
     * Compute `sm = min_live(hypot(bx - px1, by - py1) - 6.6)`. At `step == 1`, record `h1_c = sm`.
     * Update `min_c1 = minimum(min_c1, sm)`.
     * **Absorbing collision rule:** `nd = alive1 & (sm <= 0.0)`; `ttc1 = where(nd, float(step - 1), ttc1)`; `alive1 = alive1 & (~nd)`.
   * **Stage 1 -> Stage 2 Handoff (`M × 9` -> `M × 81` via `repeat_interleave(9)` over `a1`, pairing each `a1` with `a2 ∈ 0..8`):**
     `px2, py2, min_c2, ttc2, alive2` **inherit** `px1, py1, min_c1, ttc1, alive1` directly! Thus any path that died in Stage 1 (`alive1 == False`) remains dead throughout Stage 2 with its Stage-1 `ttc1 ∈ {0, 1, 2}` permanently preserved, while `min_c2` tracks the cumulative minimum clearance across all 18 frames.
   * **Stage 2 (`step = 1..15`, timeline frames `4..18`, `M × 81` states):**
     For `step in 1..15`:
     * Advance `px2, py2` (clamped) by `a2` velocities and `bx, by` by bullet velocities.
     * Compute `sm = min_live(hypot(bx - px2, by - py2) - 6.6)`.
     * Update `min_c2 = minimum(min_c2, sm)`.
     * `nd = alive2 & (sm <= 0.0)`; `ttc2 = where(nd, float(3 + step - 1), ttc2)`; `alive2 = alive2 & (~nd)`.
     After loop: `ttc2 = where(alive2, 18.0, ttc2)` (full 18-frame safe sentinel).
   * **Scoring & H1 Dominance:**
     * Endpoint normalized radius at frame 18: `end_r = hypot((px2 - CX) / HALF_W, (py2 - CY) / HALF_H)`.
     * `sc = ttc2 * 100.0 + clamp(min_c2, -10.0, 28.0) * 0.4 - 2.0 * end_r`.
     * Best continuation per `a1`: `best_a1 = sc.view(M, 9, 9).max(dim=2).values`.
     * `h1_safe = (h1_c > 0.0)`, `any_h1_safe = h1_safe.any(dim=-1, keepdim=True)`, `unsafe_mask = any_h1_safe & (~h1_safe)`.
     * `masked_best = where(unsafe_mask, -1e9, best_a1)`.
     * `hard_targets[crit_idx] = argmax(masked_best, dim=-1)` (lowest index on exact tie).
     * **Calibrated `soft_logits[crit_idx]`** (`100 / 25 = 4.0` log-odds units per frame of TTC advantage):
       `best_max = masked_best.max(dim=-1, keepdim=True).values`
       `scaled = clamp((best_a1 - best_max) / 25.0, min=-50.0, max=0.0)`
       `soft_logits[crit_idx] = where(unsafe_mask, -1e9, scaled)` (guarantees `softmax` assigns exact `0.0` probability to H1-fatal actions on critical rows whenever an H1-safe action exists).

---

## 4. Training Recipe, Reward, GAE, Loss & Diagnostics (`qrokkun_ai/v46/`)

* **Locked Training & Evaluation Streams (identical to `v31`/`v40` conventions):**
  * `updates = 1000`, `episodes = 20`, `cap = 7200`, `workers = 10` (`--pin-cores on`), `seed = 17`.
  * Training episode seeds for update `u ∈ 1..1000`: contiguous `range(100000 + (u - 1) * 20, 100000 + u * 20)`.
  * RNG offsets: `train_player_offset = 26000000`, `train_spawner_offset = 25000000`, `eval_spawner_offset = 24000000`, `perm_seed_base = 27000017` (update `u` uses `27000017 + u`), `bootstrap_seed = 17` (`10000` draws).
* **Reward & Short-Horizon GAE (`v46/episode.py` & `v46/learner.py`):**
  * `shaped_reward_v46(env, dt, done)`: `dt - 5.0` if `done` (true death) else `dt` (`distance_shaping_coef = 0.0`, zero death penalty on cap truncation, value bootstrap on cap truncation).
  * `assemble_batch(trajs, net, device, gamma=0.993, lam=0.97, reward_scale=0.2)` (explicit v46 defaults, scaled-reward / unscaled-value GAE convention matching `v40/v44/v45`), attaches precomputed `(b_tok, act_feat)` + chunked (`2048`) `compute_teacher_v46` outputs `(t_hard, t_soft_logits, is_crit)` + whole-update detached weights `w_raw = where(is_crit, 5.0, 1.0)`, `w_norm = w_raw / w_raw.mean()`, plus pre-update diagnostics (`teacher_agreement_all`, `teacher_agreement_critical`, `h1_fatal_rate_critical`, where critical-only diagnostics return `None` if `n_critical == 0`).
* **Optimization (`v46/learner.py::train`, fresh Adam, no warmup):**
  * Advantage normalization over the **full update batch**: `adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)`.
  * Explained variance (over pre-update `values` vs `returns`): `0.0` if `N < 2` or `var(returns, unbiased=False) < 1e-12`, else `1.0 - var(returns - values, unbiased=False) / var(returns, unbiased=False)`.
  * Minibatching: `epochs = 4`, `minibatch = 512`, **retaining final partial minibatch** (including `N < 512`), `expected_ordinary_steps = epochs * ceil(N / minibatch)`.
  * Per-minibatch forward: `dist, values = net.forward_from_precomputed(player_mb, b_tok_mb, pad_mb, act_feat_mb)` (with gradients flowing through both `BulletSetEncoder` branches!).
  * Clipped PPO surrogate (`clip = 0.2`): `ratio = exp(dist.log_prob(act_mb) - old_lp_mb)`, `ppo_policy_loss = -minimum(ratio * adv_mb, clamp(ratio, 0.8, 1.2) * adv_mb).mean()`.
  * Weighted teacher loss (`hard_ratio = 0.65`, `soft_ratio = 0.35`, indexed by minibatch permutation into update-wide `w_norm`):
    `hard_ce_row = cross_entropy(dist.logits, t_hard_mb, reduction="none")`
    `soft_ce_row = -(softmax(t_soft_mb, dim=-1) * log_softmax(dist.logits, dim=-1)).sum(dim=-1)`
    `teacher_loss = ((0.65 * hard_ce_row + 0.35 * soft_ce_row) * w_norm_mb).mean()`.
  * Total losses:
    `loss_actor = 1.0 * teacher_loss + 0.3 * ppo_policy_loss - 0.002 * dist.entropy().mean()`
    `loss_critic = 0.5 * ((values - returns_mb) ** 2).mean()`.
  * Optimizers: `opt_actor = Adam(net.actor_parameters(), lr=3e-4)`, `opt_critic = Adam(net.critic_parameters(), lr=1e-3)`, `clip_grad_norm_(..., 1.0)` on each branch independently. Metrics (`policy_loss`, `value_loss`, `approx_kl`, `entropy`, `hard_ce`, `soft_ce`, `teacher_loss`) are averaged across all `epochs * ceil(N / minibatch)` minibatch steps.

---

## 5. Runtime Wiring, Provenance, File Allowlist & Verification Gates

### 5.1 Spawned-Worker & Final-Pool Integration (`v46/adapter.py` & `v46/final.py`)
* `v31/core.py` spawns `_pool_worker`, which constructs `PlayerV21(hidden=hidden)` and calls module-global `core.run_episode`. Therefore `v46/adapter.py` defines:
  1. `install_runtime()`: imports `v31.core` and (AFTER any inherited imports) binds `core.PlayerV21 = _build_player_v46`, `core.run_episode = v46.episode.run_episode`, `core.source_digest = v46.fingerprint.source_digest`.
  2. Top-level importable `_pool_worker_v46(...)`: calls `install_runtime()` immediately in the spawned child process before delegating to `core._pool_worker(...)`.
  3. `EpisodePool(core.EpisodePool)`: uses `_pool_worker_v46` as the spawned worker target and installs `v46` runtime in parent so shared-memory weight layout and worker model are both `PlayerV46` and workers run `v46.episode.run_episode` (`Gv36` + unfiltered `encode_obs_v21` + pure-hazard reward).
* `v46/final.py` constructs its evaluation `EpisodePool` using `random_player_v46()` (`PlayerV46` template, NOT `PlayerV35`), loads candidate checkpoints via `PlayerV46.from_metadata(payload["architecture"])` + `load_state_dict(payload["model"], strict=True)` + `state_dict_sha256` verification, and compares paired `final64` (`800000..800063`) against preserved `Pv37 BEST u160` (`69.965625s`) and `Pv37 terminal u1000` (`70.72265625s`) using `qrokkun_ai.v35.protocol.paired` (`seed = 17`, `10000` draws).

### 5.2 Checkpoint, Manifest Semantic Schema & Closure Contract
* **Checkpoint payload** (at `u ∈ SCHEDULE = [0, 10, 20, ..., 1000]`): `model`, `architecture` (`net.architecture_metadata()`), `state_sha` (`state_dict_sha256(model)`), `actor_state_sha`, `critic_state_sha`, `actor` (`opt_actor.state_dict()`), `critic` (`opt_critic.state_dict()`), `update`, `source_tree_sha`, `torch_rng_state`.
* **No `u=0` historical-control equality gate:** `u=0` validation16 still runs and saves `evaluation-000000.json` + `initial.json`, but is NOT compared against `Pv37`'s `u=0` trajectory; `PRIMARY BEST` is selected strictly from `RL_SCHEDULE = [10, 20, ..., 1000]` (max `total_frames`, earliest tie-break) in both `v46/run.py` and `v46/final.py::closure()`.
* **`v46/fingerprint.py` & `v46/protocol.py`:** `source_files()` = `v40.fingerprint.source_files()` + `qrokkun_ai/v46/*.py` + `qrokkun_ai/v46/contract.json` (excluding `tests/`, never touching `v44`/`v45`). `v46/protocol.py::archive_source()` archives `v46.fingerprint.source_files()` directly; historical `Pv37` control verification keeps `v35`/`v40` control pins intact.
* **`manifest.json` `semantic` schema & `v46/final.py::closure()` checks:**
  * Semantic fields checked exact against `v46/contract.json` + `v46/fingerprint.source_digest()`: `schema = "pv46_manifest_v1"`, `nonformal = False`, `source_tree_sha`, `updates`, `episodes`, `cap`, `workers`, `seed`, `observation_mode = "unfiltered_v21"`, `architecture_spec` (`architecture`, `bullet_embed_dim`, `attn_heads`, `hidden`, `action_hidden`, `max_bullets`, `horizons`), `teacher_spec` (`type = "hierarchical_turn_escape_v46"`, `d1 = 3`, `d2 = 15`, `bullet_r = 2.6`, `h12_margin = 2.0`, `soft_temp = 25.0`), `dagger_weight`, `hard_ratio`, `soft_ratio`, `critical_weight`, `ppo_weight`, `entropy_coef`, `gamma`, `lam`, `death_penalty`, `distance_shaping_coef`, `reward_scale`, `actor_lr`, `critic_lr`, `epochs`, `minibatch`, `clip`, `max_grad_norm`, `rng_offsets` (`train_player`, `train_spawner`, `eval_spawner`, `perm_seed_base`, `bootstrap_seed`), `initial_player_state_sha`, `spawner_file_sha`, `spawner_state_sha`, `checkpoint_boundaries = SCHEDULE`, `validation_boundaries = SCHEDULE`, `best_selection_boundaries = RL_SCHEDULE`.
  * `closure()` verifies: `formal == True`, `status.json` complete & zero errors/stops, `source.tar` SHA matches manifest and contains exact `v46` source set, all 10 workers clean (`frozen_S_verified`, `cuda_initialized == False`, `source_tree_sha` match), all 1,000 `updates.jsonl` rows exact seed windows + episode/frame/Adam-step accounting, all 101 checkpoints + evaluations present & hash-matched, `best_update ∈ RL_SCHEDULE` matches earliest-tie argmax over `RL_SCHEDULE`, `best/initial/latest/terminal.json` pointer consistency.

### 5.3 Create-Only File Allowlist (`qrokkun_ai/v46/`)
1. `qrokkun_ai/v46/__init__.py` — package marker
2. `qrokkun_ai/v46/contract.json` — locked hyperparameters, architecture/teacher specs, RNG offsets, `initial_player_state_sha`, spawner/control hashes
3. `qrokkun_ai/v46/fingerprint.py` — `source_files()`, `source_digest()` (independent of `v44`/`v45`)
4. `qrokkun_ai/v46/roles.py` — `Pv46` role/contract/stage-module registry
5. `qrokkun_ai/v46/model.py` — `PlayerV46`, `BulletSetEncoder`, `precompute_inputs()`, `from_metadata()`
6. `qrokkun_ai/v46/initialization.py` — deterministic `random_player_v46(seed=17)` + locked spawner wrapper
7. `qrokkun_ai/v46/teacher.py` — batched GPU/CPU `compute_teacher_v46()`
8. `qrokkun_ai/v46/episode.py` — `shaped_reward_v46()` + `run_episode()` (`v37.world.LearnedEnv` + unfiltered `encode_obs_v21`)
9. `qrokkun_ai/v46/adapter.py` — `install_runtime()`, `_pool_worker_v46`, `EpisodePool`
10. `qrokkun_ai/v46/learner.py` — `optimizers()`, `assemble_batch()`, `train()`
11. `qrokkun_ai/v46/protocol.py` — schedules (`SCHEDULE`, `RL_SCHEDULE`), `training_seeds()`, `archive_source()`, `control-pins` CLI
12. `qrokkun_ai/v46/run.py` — training entrypoint (`--smoke` & formal)
13. `qrokkun_ai/v46/final.py` — `closure()` + `final64` paired evaluation entrypoint
14. `qrokkun_ai/v46/supervise.py` — detached supervisor (`train -> final`, cooperative cancellation)
15. `qrokkun_ai/v46/README.md` — package summary
16. `qrokkun_ai/v46/tests/__init__.py` & `qrokkun_ai/v46/tests/test_v46.py` — focused CPU test suite

### 5.4 Mandatory Verification Gates (`AGENTS.md §2.2`: <= 15 CPU tests, < 30s)
1. **`PlayerV46` Architecture & Gradients:** exact permutation invariance across live bullets & pad positions (`max_abs_diff < 1e-5`); 0-live-bullet finite forward/backward; `N=1` compacted fast path vs batched path equivalence (`< 1e-5`); disjoint & 100%-covering `actor_parameters()`/`critic_parameters()`; `from_metadata()` strict roundtrip; deterministic `random_player_v46(17)` hash match.
2. **Deterministic `teacher_v46` Oracle Fixtures:** hand-constructed fixtures covering (a) 0-bullet normal center-pull, (b) normal H12-safe corridor, (c) critical Stage-1 collision at frame 2 verifying absorbing death (Stage 2 cannot resurrect), (d) critical Stage-2 turn escape where straight-line dies at frame 5 but turn survives all 18 frames, and (e) critical H1-dominance verifying `hard_target` is H1-safe and `softmax(soft_logits)` puts exact `0.0` probability on H1-fatal actions; plus batch-order independence.
3. **Learner, Critical Weighting & Edge Cases:** update-wide `w_norm.mean() == 1.0` with exact `5x` ratio; `N=1` and `N=5` partial-minibatch handling (`expected_ordinary_steps` exact, singleton EV `== 0.0`, `n_critical == 0` returning `None` for critical-only diagnostics); verifying **BOTH** `policy_b_enc`/`policy_b_attn` AND `value_b_enc`/`value_b_attn` weights actually change after one `learner.train()` call (proving no accidental `no_grad()` detachment!).
4. **Spawned-Worker Pool Test:** seeded `EpisodePool` (`workers=1`, `seeds=[80000, 80001]`, `cap=600`) proving child reconstructs `PlayerV46`, executes unfiltered `encode_obs_v21`, and returns pure-hazard rewards (`1/60` on live-bullet non-death frames, `1/60 - 5.0` on true death).
5. **Separated Smoke & Formal Closure Gates:**
   * CPU `--smoke` CLI (`U=2, E=3, cap=180`, smoke `validation = [0, 1, 2]`, `best_update ∈ {1, 2}`, `formal == False`, finite checkpoints & logs).
   * Separate synthetic formal closure fixture verifying `final.closure()` accepts valid formal artifacts, rejects `nonformal == True`, rejects `best_update == 0`, and rejects mismatched semantic knobs (`critical_weight`, `distance_shaping_coef`).
6. **GB10 Pre-Launch Gate:** full repo regression + independent `codex exec --model gpt-6.1-sol` read-only code review PASS + GB10 CUDA `--smoke` exit 0 before formal `U=1000` launch (~4–5.5h estimated wall time; 16h hard deadline).
