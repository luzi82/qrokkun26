# qrokkun_ai.v46 (Pv46 — Branch B)

Set-Attention Multi-Horizon Pure NN (`PlayerV46`) + 106s Pure-Observation Hierarchical Turn-Escape Teacher (`teacher_v46`) + 5x Update-Normalized Critical-State DAgger + Short-Horizon Pure-Hazard Auxiliary PPO.

- Design spec: `docs/designs/pv46_set_attention_turn_escape_dagger_ppo.md`
- Independent of `v44` and `v45`; inference is 100% pure NN (`argmax`, zero teacher/search/action-mask).
- Entrypoints:
  - `python -m qrokkun_ai.v46.protocol --control-dir ... --control-pins ...`
  - `python -m qrokkun_ai.v46.supervise --role Pv46 ...`
  - `python -m qrokkun_ai.v46.run ...` / `python -m qrokkun_ai.v46.final ...`
