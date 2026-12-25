# EPI+ — Improving Safe Continuous-time Multi-Agent RL

Course project (Reinforcement Learning). We re-implement and improve:

> Wang, Zhang, Pu, Li, Qureshi. **Safe Continuous-time Multi-Agent Reinforcement Learning via Epigraph Form.** ICLR 2026.
> Paper: [`paper/EPI_ICLR2026_official_proceedings.pdf`](paper/EPI_ICLR2026_official_proceedings.pdf) · [OpenReview](https://openreview.net/forum?id=U6z5Y1htbe)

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
| `presentation/` | Interactive HTML presentation and live demo |
| `reference/epi_official/` | The authors' official code (MIT), kept unmodified as a reference |
| `notes/` | Plan and notes |
