# Pv44 — Warm-Start Actor + Iterative Critic Warmup + Short-Horizon KL-PPO

Implements the audited EGM design in `docs/designs/pv44_warmstart_short_horizon_kl_ppo.md`.

## Key Changes (Integrated Bundle vs `Pv37` / `Pv42`)
- **Initialization (`u0`):** Actor (`policy_body`, `policy_head`) warm-started strictly from `Pv37 BEST u160`; Critic (`value_body`, `value_head`) freshly initialized from `random_player()` (`seed=17`); frozen `ref_model` loaded from `Pv37 BEST u160`.
- **Reward & Short-Horizon GAE:** `death_penalty = -5.0`, `gamma = 0.993`, `lam = 0.97`, `reward_scale = 0.2`.
- **Phase 1 (Critic Warmup):** `W = 20` updates (`seeds 80000..80399`) optimizing only `opt_critic` (`lr=1e-3`) with per-update CPU pool critic sync and bit-exact actor immutability verification (`actor_steps == 0`).
- **Phase 2 (KL-PPO):** `U = 1000` updates (`E = 20`, `seeds 100000..119999`), `actor_loss = 1.0 * PPO + 0.02 * KL(pi || pi_ref) - 0.005 * entropy`, `dagger_weight = 0.0`, `actor_lr = 1e-4`, `critic_lr = 1e-3`.
- **Selection & Final Evaluation:** `PRIMARY BEST` selected strictly from RL-updated checkpoints `u in {10, 20, ..., 1000}` (excluding unmodified `u = 0`); `SECONDARY` is `terminal u1000`; paired `final64` (`800000..800063`) compared against pinned saved `Pv37` without rerunning `Pv37`.
