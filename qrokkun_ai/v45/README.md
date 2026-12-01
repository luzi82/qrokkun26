# Pv45 — Pure Survival-Hazard Reward + Zero-Entropy Reverse-KL PPO

Implements the audited EGM design in `docs/designs/pv45_pure_hazard_zero_entropy_kl_ppo.md`.

## Protocol
- **Initialization (`u0`):** Actor (`policy_body`, `policy_head`) warm-started from pinned `Pv37 BEST u160`; critic (`value_body`, `value_head`) freshly initialized from `random_player()` (`seed=17`); frozen `ref_model` is the same `Pv37 BEST u160` checkpoint.
- **Reward:** `shaped_reward_v45` returns `float(base) - (5.0 if done and env.dead else 0.0)`. `distance_shaping_coef = 0.0`. Alive and censored frames score `DT = 1/60`; a true death scores `DT - 5.0`.
- **Phase 1 (critic warmup):** `W = 20` updates (`seeds 80000..80399`) optimize only `opt_critic` (`lr=1e-3`) with per-update CPU pool sync. `actor_steps == 0` and `actor_state_sha` stay at the warm-start digest. Writes `checkpoint-warmup.pt`.
- **Phase 2 (zero-entropy reverse-KL PPO):** `U = 1000` updates (`E = 20`, `seeds 100000..119999`). `actor_loss = 1.0 * policy_loss + 0.02 * KL(pi || pi_ref)` with `entropy_coef = 0.0`. `entropy` is still logged every update. `dagger_weight = 0.0`, `gamma = 0.993`, `lam = 0.97`, `reward_scale = 0.2`, `actor_lr = 1e-4`, `critic_lr = 1e-3`.
- **Selection:** `PRIMARY BEST` is the earliest maximum `validation16` among RL checkpoints `u in {10, 20, ..., 1000}` (`u = 0` excluded). `SECONDARY` is terminal `u1000`. Paired `final64` (`800000..800063`) is compared with the pinned saved `Pv37` result.
