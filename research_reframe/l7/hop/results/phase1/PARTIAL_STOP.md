# L7 HOP Phase 1-lite — PARTIAL STOP (2026-12-10)

Stopped at a clean point per architect instruction following `research_reframe/l7_design/reviews/ASSUMPTION_AUDIT_20261210.md` (Phase 1 synthetic results cannot change the real-data decision to hand-compute I078a event features).

## Saved Artifacts (Tuning Block `20261210` Only)
- Code: `nullmarket/hop_worlds.py` (`sha256 = 761bfd4353cc6bd4e10014d962379a498911ff268db2257e72f646e30e8013ec`), `l7/hop/{models,engine,run_hop,test_phase1}.py`.
- Unit tests: `test_phase1.py` **6/6 passed** (`9.12s`).
- RTX 4060 GPU profile: `PHASE1_PROFILE.json` (all 5 NN arms `VRAM <= 2.91 GiB <= 5 GB`, `72–91%` GPU utilization, RSS `1.51 GiB`).
- World-validity & shortcut audit: `PHASE1_VALIDITY.json` (**ALL PASS** on 5 tuning panels: Ridge shortcut `0.2219 < 0.35`, LGBM shortcut `0.2158 < 0.35`, `A7 - max(A1_param, A6) = +0.4347 >= 0.20`).
- Tuning run (`--mode tune`): cancelled cleanly mid-run; partial tuning checkpoints (if any) are under `ckpts_tune/`.
- **Test block `20291210`: NOT TOUCHED.**
