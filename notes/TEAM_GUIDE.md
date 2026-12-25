# Team guide

## The project in one paragraph

We re-implemented **EPI** ("Safe Continuous-time Multi-Agent RL via Epigraph Form", ICLR 2026) in PyTorch, on the paper's continuous-time multi-particle tasks. We audited it against the authors' code and found seven issues (notes/FINDINGS.md), two of which had to be fixed before EPI learned at all in our setup. We then built **EPI+**, which adds four upgrades, each aimed at a weakness the paper's own appendix reports:

- **U1:** noise-robust planning, using an ensemble of dynamics models.
- **U2:** a critic that stays consistent as the time step Δt changes.
- **U3:** an execution-time safety shield, a second-order control barrier function (CBF).
- **U4:** handling obstacles that appear in the middle of an episode.

All training runs on Kaggle.

## Who presents what (16 slides)

| Member | Slides | Live part to drive |
|---|---|---|
| 1 · Problem & theory | 1 title, 2 problem, 3 epigraph form, 4 value landscape (3D) | Drag the **z slider** (slide 3), tick "show penalty version"; drag to rotate the 3D surface and switch Epigraph/Penalty (slide 4) |
| 2 · Algorithm | 5 pipeline, 6 critic and actor, 7 findings F1–F7 | Click each pipeline block to show its equation |
| 3 · Environments | 8 environments, 9 oscillator (F1) | Switch scenarios and press **Resample episode** (slide 8); set v₁ high and v₂ negative to show the paper's CBF crossing the limit (slide 9) |
| 4 · Tests & reproduction | 10 test suite, 11 live code, 12 reproduction results | Filter the test list (e.g. "shield"); press **Insert a bug** → **Run tests** → **Reset code**; switch scenario and curve |
| 5 · EPI+ & demo | 13 upgrades, 14 EPI+ results, 15 live sandbox, 16 conclusion | Step through the stress tests (slide 14); in the sandbox, **click in an arena to drop an obstacle**, then raise Δt and noise |

Presenter notes for every slide: press **N**. All slides: **O**. Arrow keys move between slides. The timer shows the time since the current member's first slide.

## Running the presentation

- Online: the published page (private; share it from its Share menu).
- Offline: open `presentation/EPI_plus_presentation.html` in Chrome or Firefox. The 3D view and charts load their libraries from a CDN, so they need internet; everything else works offline.

## Re-running experiments (no load on your laptop)

```bash
.venv/bin/kaggle auth login                                   # once
.venv/bin/python scripts/kaggle_run.py enqueue main:1/7       # queue a shard
.venv/bin/python scripts/kaggle_run.py daemon                 # keeps 5 Kaggle sessions busy, downloads results
.venv/bin/python scripts/kaggle_run.py status
```

Run groups are defined in `scripts/run_batch.py`:

| Group | Runs | What it is |
|---|---|---|
| `main` | 27 | Paper reproduction |
| `epi_stress` | 9 | EPI plus stress tests |
| `plus_main` | 9 | EPI+ |
| `plus_ablation` | 15 | Each upgrade alone |
| `plus_noise` | 12 | U1 under training noise |
| `extra` | 18 | Line and Coop-Nav |
| `ablation` | 12 | Paper Fig. 5 |

## Rebuilding the page after new results

```bash
.venv/bin/python scripts/aggregate_results.py
.venv/bin/python scripts/export_demo.py results/runs/epistress_formation_s113 --as epi
.venv/bin/python scripts/export_demo.py results/runs/epiplus_formation_s113 --as epiplus
.venv/bin/python scripts/build_presentation.py
```

## Questions to expect

- **Why not MuJoCo?** The laptop has no GPU, and the multi-particle tasks are where the paper's main safety comparisons are. MuJoCo is listed as future work.
- **Is the shield a guarantee?** It enforces a second-order CBF condition at every step, for known agent dynamics and known obstacle geometry. Discrete time and the actuator limits (|u| ≤ 1) mean it is not a formal proof for arbitrary Δt. We report the violation rate we measured.
- **Why do your numbers differ from the paper's?** Our constraint scale and episode budget differ. Also, F6 and F7 were needed before EPI learned at all in our setup. So we compare trends and rankings, not absolute values.
