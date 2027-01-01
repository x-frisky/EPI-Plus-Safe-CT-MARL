# EPI+ — Improving Safe Continuous-time Multi-Agent RL

Course project (Reinforcement Learning). I re-implemented and improved:

> Wang, Zhang, Pu, Li, Qureshi. **Safe Continuous-time Multi-Agent Reinforcement Learning via Epigraph Form.** ICLR 2026.
> Paper: [ICLR 2026 proceedings PDF](https://proceedings.iclr.cc/paper_files/paper/2026/file/150398ac1ba98266532afa20c3eaf303-Paper-Conference.pdf) · [OpenReview](https://openreview.net/forum?id=U6z5Y1htbe) · [ICLR poster page](https://iclr.cc/virtual/2026/poster/10009261)
>
> The PDF is not stored in this repo. To keep a local copy, download it into `paper/` (that folder is git-ignored).

Write-up: [What I found re-implementing an ICLR 2026 safe multi-agent RL paper](https://x-frisky.github.io/posts/epi-plus.html)

## Final results

Final method: **EPI with my fixes F6–F7, plus the U3 safety shield.** All numbers come from Kaggle runs (100 held-out episodes per seed); full tables are in [`notes/RESULTS.md`](notes/RESULTS.md).

| What | Result |
|---|---|
| Paper's method as published (Formation, 1,000 episodes, pilot) | distance 0.92, collisions in 90% of episodes: did not learn |
| With my fixes F6 + F7 (same budget) | distance 0.39, 0% collisions |
| With my fixes, full training (30k episodes, 3 seeds) | distance 0.08 on Formation; MAPPO-Lagrangian 1.40 |
| + my shield U3, Target | collisions 40% → 17%, distance unchanged |
| + my shield U3, Corridor | collisions 13% → 7%, distance unchanged |
| + shield, tower dropped mid-episode | Target 52% → 23%, Corridor 30% → 10% |
| U1 (ensemble), U2 (discrete residual) | made results worse: reported as negative results, not in the final method |

The stress-test and per-upgrade tables use 2 seeds for some settings (the last Kaggle shards were skipped to finish on time).

Presentation: open `presentation/site/index.html` (slides with live 3D drones). Training on Kaggle and other run instructions: [`notes/RUN_GUIDE.md`](notes/RUN_GUIDE.md).

Findings about the paper and its official code: [`notes/FINDINGS.md`](notes/FINDINGS.md).

**Full project report** (every model, improvement, slide and graph explained): [`docs/PROJECT_REPORT.md`](docs/PROJECT_REPORT.md).

**PDFs:** `.venv/bin/python scripts/export_pdf.py` (all slides, `export/EPI_plus_presentation.pdf`), then `scripts/report_charts.py` and `scripts/make_report_pdf.py` (detailed report, `export/EPI_plus_project_report.pdf`).

**Sharing:** `.venv/bin/python scripts/export_share.py` writes `export/EPI_plus_presentation.zip` (open `index.html`, no install) and `export/EPI_plus_live_demo.zip` (presentation + live server + models; run `start_live_demo.sh` or `start_live_demo.bat`).

The full plan is in [`notes/PROJECT_PLAN.md`](notes/PROJECT_PLAN.md).

## How to run

All commands run from the project folder after the setup below.

| What | Command | Then |
|---|---|---|
| Presentation (offline) | open `presentation/site/index.html` in Chrome or Firefox | arrow keys move, **N** shows presenter notes |
| **Live demo with the real Python code** | `.venv/bin/python scripts/live_server.py` | open http://127.0.0.1:8000/live.html (the whole deck is served there too) |
| Automated demo with subtitles | open `presentation/site/tour.html` ("Auto demo" in the deck) | press Play; "Voice: on" reads the subtitles aloud |
| All tests | `.venv/bin/pytest -q` | 63 tests, about 5 minutes |
| Final results tables | `.venv/bin/python scripts/aggregate_results.py && .venv/bin/python scripts/make_results_md.py` | writes `results/summary.json` and `notes/RESULTS.md` |
| Rebuild the presentation | `.venv/bin/python scripts/build_deck.py` | writes `presentation/site/` |
| Train one run (slow on a laptop) | `.venv/bin/python scripts/train.py --algo epi --scenario formation --episodes 3000` | about 10 minutes; the real runs used 30k episodes on Kaggle |
| Train on Kaggle | see `notes/RUN_GUIDE.md` | needs `.venv/bin/kaggle auth login` |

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
| `src/epiplus/` | The implementation: envs, models, algo, safety, eval, export |
| `tests/` | pytest suite |
| `scripts/` | Training, evaluation, sweeps, benchmarks |
| `configs/` | Per-scenario configs |
| `results/` | Measured results (CSV, JSON, figures) |
| `presentation/` | `site/`: the built presentation (served by the live server); `source/`: its pages, styles, scripts and exported policies |
| `reference/epi_official/` | The authors' official code (MIT), kept unmodified as a reference |
| `notes/` | Plan and notes |
