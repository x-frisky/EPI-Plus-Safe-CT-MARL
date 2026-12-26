# EPI+ — Improving Safe Continuous-time Multi-Agent RL

Course project (Reinforcement Learning). We re-implement and improve:

> Wang, Zhang, Pu, Li, Qureshi. **Safe Continuous-time Multi-Agent Reinforcement Learning via Epigraph Form.** ICLR 2026.
> Paper: [ICLR 2026 proceedings PDF](https://proceedings.iclr.cc/paper_files/paper/2026/file/150398ac1ba98266532afa20c3eaf303-Paper-Conference.pdf) · [OpenReview](https://openreview.net/forum?id=U6z5Y1htbe) · [ICLR poster page](https://iclr.cc/virtual/2026/poster/10009261)
>
> The PDF is not stored in this repo. To keep a local copy, download it into `paper/` (that folder is git-ignored).

## Final results

Final method: **EPI with our fixes F6–F7, plus the U3 safety shield.** All numbers come from Kaggle runs (100 held-out episodes per seed); full tables are in [`notes/RESULTS.md`](notes/RESULTS.md).

| What | Result |
|---|---|
| Paper's method as published (Formation, 1,000 episodes, pilot) | distance 0.92, collisions in 90% of episodes: did not learn |
| With our fixes F6 + F7 (same budget) | distance 0.39, 0% collisions |
| With our fixes, full training (30k episodes, 3 seeds) | distance 0.08 on Formation; MAPPO-Lagrangian 1.40 |
| + our shield U3, Target | collisions 40% → 17%, distance unchanged |
| + our shield U3, Corridor | collisions 13% → 7%, distance unchanged |
| + shield, tower dropped mid-episode | Target 52% → 23%, Corridor 30% → 10% |
| U1 (ensemble), U2 (discrete residual) | made results worse: reported as negative results, not in the final method |

The stress-test and per-upgrade tables use 2 seeds for some settings (the last Kaggle shards were skipped to finish on time).

Presentation: open `presentation/site/index.html` (hub plus one page per member, live 3D drones). Team instructions: [`notes/TEAM_GUIDE.md`](notes/TEAM_GUIDE.md).

Findings about the paper and its official code: [`notes/FINDINGS.md`](notes/FINDINGS.md).

The full plan is in [`notes/PROJECT_PLAN.md`](notes/PROJECT_PLAN.md).

## Setup (CPU only)

```bash
python3 -m venv .venv
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install -e . --no-deps
.venv/bin/pytest -q
```

## Layout

| Path | Contents |
|---|---|
| `src/epiplus/` | Our implementation: envs, models, algo, safety, eval, export |
| `tests/` | pytest suite |
| `scripts/` | Training, evaluation, sweeps, benchmarks |
| `configs/` | Per-scenario configs |
| `results/` | Measured results (CSV, JSON, figures) |
| `presentation/` | Presentation: `deck/` sources, `site/` built pages (`scripts/build_deck.py`) |
| `reference/epi_official/` | The authors' official code (MIT), kept unmodified as a reference |
| `notes/` | Plan and notes |
