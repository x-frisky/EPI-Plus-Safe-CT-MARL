# Team guide

## The project in one paragraph

We re-implemented **EPI** ("Safe Continuous-time Multi-Agent RL via Epigraph Form", ICLR 2026) in PyTorch, on the paper's continuous-time multi-particle tasks. We audited it against the authors' code and found seven issues (notes/FINDINGS.md), two of which had to be fixed before EPI learned at all in our setup. We then built **EPI+**, which adds four upgrades, each aimed at a weakness the paper's own appendix reports:

- **U1:** noise-robust planning, using an ensemble of dynamics models.
- **U2:** a critic that stays consistent as the time step Δt changes.
- **U3:** an execution-time safety shield, a second-order control barrier function (CBF).
- **U4:** handling obstacles that appear in the middle of an episode.

All training runs on Kaggle.

## Who presents what

The presentation is a small website: a hub page plus one page per member, in the same style as our FYP defense deck. Each member's page ends with an FAQ slide; click a question to open its answer. Pressing → on a member's last slide opens the next member's page.

| Page | Member | Slides | Live part to drive |
|---|---|---|---|
| `index.html` | 1 opens | Cover (live trained policy), outline, results at a glance | Click a member card to jump to that page |
| `m1.html` | 1 · Problem & theory | Problem, base paper, epigraph trick, 3D value surface, FAQ | Drag the **z slider**, tick the penalty box; drag to rotate the 3D surface |
| `m2.html` | 2 · Algorithm & audit | Pipeline, losses and networks, findings F1–F7, FAQ | Click each pipeline block |
| `m3.html` | 3 · Environments | Live arena, irregular Δt, oscillator bug (F1), FAQ | **Click the arena to drop an obstacle**, switch scenarios; **Resample episode**; set v₁ high and v₂ negative |
| `m4.html` | 4 · Tests & reproduction | Test suite, live code, learning curves, summary table, FAQ | Filter tests ("shield"); **Insert a bug** → **Run tests** → **Reset code**; switch scenario and curve |
| `m5.html` | 5 · EPI+ & demo | Upgrades, stress tests, each upgrade alone, sandbox, conclusion, FAQ | Step through the tests; in the sandbox **click to drop obstacles**, raise Δt and noise |

Keys: ← → move between slides (and pages), **N** shows presenter notes, **T** switches light/dark. Put your names in the `TEAM` list at the top of `presentation/source/deck.js`, then rebuild.

## Running the presentation

- Online: the published page (private until you share it from its Share menu).
- Offline: open `presentation/site/index.html` in Chrome or Firefox. Charts and the 3D view load their libraries from a CDN, so they need internet.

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
.venv/bin/python scripts/build_deck.py
```

## Questions to expect

- **Why not MuJoCo?** The laptop has no GPU, and the multi-particle tasks are where the paper's main safety comparisons are. MuJoCo is listed as future work.
- **Is the shield a guarantee?** It enforces a second-order CBF condition at every step, for known agent dynamics and known obstacle geometry. Discrete time and the actuator limits (|u| ≤ 1) mean it is not a formal proof for arbitrary Δt. We report the violation rate we measured.
- **Why do your numbers differ from the paper's?** Our constraint scale and episode budget differ. Also, F6 and F7 were needed before EPI learned at all in our setup. So we compare trends and rankings, not absolute values.
