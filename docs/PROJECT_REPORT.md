# EPI+ — Project report

Reinforcement Learning course project. This document explains everything we did, every model we trained, every improvement and its measured effect, and every slide, graph and live demo in our presentation.

- Code and data: https://github.com/x-frisky/EPI-Plus-Safe-CT-MARL
- Base paper: X. Wang, L. Zhang, H. Pu, H. Li, A. H. Qureshi, *Safe Continuous-time Multi-Agent Reinforcement Learning via Epigraph Form*, ICLR 2026 (Purdue University), OpenReview U6z5Y1htbe.

---

## 1. Summary in one page

**Problem.** A team of robots (we draw them as drones) must reach goals in a shared arena without colliding with obstacles or each other. Decisions happen at irregular moments in time, so the problem is posed in continuous time. Each robot decides only from its own sensors.

**Base method (EPI).** The paper rewrites the constrained problem in *epigraph form*: instead of one value function with a collision penalty (which jumps at obstacle edges and cannot be learned well), it learns two smooth critics — the future cost and the worst future constraint — and combines them with a budget variable *z*. Critics are trained with physics-informed losses on the Hamilton–Jacobi–Bellman (HJB) equation, and each robot's policy minimizes a Hamiltonian through learned dynamics models.

**What we did.**

1. **Re-implemented EPI from scratch** in PyTorch, with the paper's continuous-time multi-particle environments, an exact-answer oscillator test system, and the paper's baselines (MAPPO-Lagrangian and EPI without the epigraph form).
2. **Audited the paper against the authors' code** and found seven issues (F1–F7). Two of them, **F6 and F7, had to be fixed before EPI learned at all** in our faithful setup.
3. **Designed four upgrades (U1–U4)**, one per weakness the paper reports in its own appendix, and tested each one.
4. **Trained about 50 runs on Kaggle** (3 seeds, 30,000 episodes each for the main runs) and evaluated each on 100 held-out episodes and 11 stress tests.
5. Built a **five-presenter interactive presentation** with live 3D drones running the trained networks, an automated demo with subtitles, and a **live server** that runs our real Python code.

**Headline results.**

| Result | Numbers |
|---|---|
| The paper's method as published did not learn in our setup | Formation, 1,000 episodes: final distance **0.92**, collisions in **90%** of test episodes |
| Our fixes F6 + F7 make it learn | same budget: **0.39**, **0%** collisions; after full training (30k episodes, 3 seeds): **0.077** |
| EPI (with our fixes) beats the paper's main baseline | final distance 0.08 / 0.11 / 0.54 vs MAPPO-Lagrangian 1.40 / 1.51 / 1.43 (Formation / Target / Corridor) |
| Our shield (U3) makes it safer where it was unsafe | collisions Target **40% → 16.5%**, Corridor **13% → 7%**; with a tower dropped mid-episode Target **52% → 22.5%**, Corridor **30% → 10%**; distance to goal unchanged |
| Two learning upgrades did not work | U1 (ensemble) and U2 (discrete residual) made results worse; reported as negative results |

**Final method (what we call EPI+ in the presentation):** the paper's EPI **+ our fixes F6–F7 + the U3 safety shield.**

---

## 2. Where the project stands

| Deliverable | Status | Where |
|---|---|---|
| Implementation of the core algorithm | Done | `src/epiplus/algo/epi.py` |
| Baselines (MAPPO-Lagrangian, EPI w/o epigraph) | Done | `src/epiplus/algo/mappo_lag.py`, `epigraph=False` switch |
| Environments (5 continuous-time multi-agent tasks + oscillator) | Done | `src/epiplus/envs/` |
| Safety shield (U3) | Done | `src/epiplus/safety/cbf_shield.py` |
| Automated tests (pytest) | Done: 63 tests, all pass on Kaggle | `tests/`, `results/pytest_*.xml` |
| Training and evaluation on Kaggle | Done: 50 finished runs used | `results/runs/` (local), `results/summary.json` |
| Results tables | Done | `notes/RESULTS.md` |
| Audit findings | Done | `notes/FINDINGS.md` |
| Interactive presentation, one page per presenter, FAQ per part | Done | `presentation/site/` |
| Presenter notes per slide | Done | press **N** in the deck |
| 3D scenes, live charts, interactive math and architecture diagrams | Done | see section 9 |
| Editable, runnable code with live tests | Done | Member 4, slide "Live code" |
| Live split-screen sandbox with obstacles dropped mid-run | Done | Member 5, slide "Live sandbox" |
| Automated demo with subtitles (and optional voice) | Done | `tour.html` ("Auto demo") |
| Live server running the real Python code | Done | `scripts/live_server.py` → `live.html` |
| This report | Done | `docs/PROJECT_REPORT.md` |

**Known limits of the evidence**

- The stress-test and per-upgrade tables use 2 seeds for several settings (the last Kaggle shards were skipped to finish on time); the main reproduction uses 3 seeds.
- The "paper as published" numbers come from a single-seed pilot run (1,000–3,000 episodes, 20 test episodes), not from a full 3-seed run.
- Presenter names in the deck are placeholders ("Member 1" … "Member 5"); edit `TEAM` in `presentation/source/deck.js`.

---

## 3. The base paper

### 3.1 Continuous-time constrained problem

Each robot *i* has a position and velocity; the joint state is *x*, the joint action (accelerations) is *u*. The goal is to minimize the discounted integral of a task cost *l* (distance to goal) while keeping a constraint *c(x) ≤ 0* (no overlap) at all times:

v(x) = min over u of ∫ γ^(τ−t) l(x(τ), u(τ)) dτ  subject to  c(x(τ)) ≤ 0 for all τ ≥ t   (paper Eq. 2)

### 3.2 The epigraph trick

Penalizing collisions makes *v* discontinuous at the obstacle boundary. EPI introduces a budget *z* and two value functions:

- **V_ret(x)**: the future cost (return).
- **V_cons(x)**: the worst future constraint value.

The epigraph value Ṽ(x, z) = max{ V_cons(x), V_ret(x) − z } (Eq. 9) is continuous, and the original value is recovered as the smallest safe budget, z* = min{ z : Ṽ(x, z) ≤ 0 } (Eq. 8, Lemma 3.1).

### 3.3 The EPI training loop (one update per episode)

1. **Rollout.** 50 decisions over 5 s with irregular Δt (Dirichlet split). Each policy sees its own observation and Δt.
2. **Outer step.** Compute z* for every visited state.
3. **Models.** Learn the dynamics f, task cost l and constraint c from transitions (Eq. 17).
4. **Critics.** Train V_ret and V_cons with three losses: the HJB residual (Eq. 10), the rollout target (Eq. 11), and value-gradient iteration (VGI, Eq. 12).
5. **Actor.** Each policy minimizes the epigraph Hamiltonian ∇Ṽ · f̂ − ∂_zṼ · l̂ + ln γ · Ṽ through the learned models (Eq. 18–19).

Centralized training (critics see the full state), decentralized execution (each policy sees only its own observation).

---

## 4. Every model we trained or used

### 4.1 EPI (our implementation) — `src/epiplus/algo/epi.py`

| Network | Count | Input | Architecture | Trained by |
|---|---|---|---|---|
| Return critic V_ret | one per agent | global state x (positions, velocities, obstacle positions) + time left τ | 128-128-1, tanh | HJB residual + target + VGI |
| Constraint critic V_cons | one per agent | same | 128-128-1, tanh | same, 10 extra regression steps per update |
| Dynamics model f_ξ | shared | x, joint action, Δt | residual form x′ = x + Δt·g(x, u, Δt), 128-128-d | regression on a replay buffer (50k transitions, 10 steps × batch 256 per episode) |
| Task-cost model l_φ | one per agent | x, joint action, Δt | 128-128-1 | regression |
| Constraint-cost model c_φ | one per agent | x, joint action, Δt | 128-128-1 | regression |
| Policy π_θ | one per agent | own observation o_i, Δt | 128 ReLU – 128 ReLU – 64 AdaptiveTanh – 2 AdaptiveTanh | minimize the epigraph Hamiltonian |

Hyperparameters (paper Table 1 where given, official code otherwise): γ = 0.99 per second, actor learning rate 1e-4, critic 1e-3, model 1e-3, z ∈ [0, 10], z_bias = 0.02 (official 0.2, rescaled for our constraint scale), task cost = distance / 2, exploration noise variance 0.1, gradient clip 1.0. Training: 30,000 episodes × 50 decisions per run for the main results.

### 4.2 "EPI without epigraph" (ablation baseline)

Same code with `epigraph=False`: one value function trained on cost + collision penalty, exactly the discontinuous formulation the paper argues against.

### 4.3 MAPPO-Lagrangian (the paper's main baseline) — `src/epiplus/algo/mappo_lag.py`

Multi-agent PPO with Gaussian policies (learned log-std), a return critic and a cost critic, and a Lagrange multiplier λ updated by dual ascent on the collision cost. Adapted to continuous time with Δt-aware generalized advantage estimation (GAE) and a small HJB residual term. Settings: γ 0.99, GAE λ 0.95, PPO clip 0.2, 5 epochs per update, actor lr 3e-4, critic lr 1e-3, λ lr 0.05, cost budget 0.

### 4.4 Our upgrades (EPI+ switches; all off = EPI)

| Upgrade | Target weakness (paper appendix) | What it changes | Outcome |
|---|---|---|---|
| U1 Ensemble dynamics | fails under medium/high noise (App. D.2) | 5 dynamics models trained on bootstrap resamples; the actor minimizes mean + κ·std of the Hamiltonian (κ = 1) | **Negative**: alone on Formation, collisions 2% → 46% |
| U2 Δt-consistent critic | worse as Δt grows (App. D.3) | exact one-step residual (γ^Δt·Ṽ(x′) − Ṽ(x))/Δt + l, trained over a wider Δt range | **Negative**: final distance 0.12 → 0.31 |
| U3 Safety shield | safety is only learned | second-order control barrier function (HOCBF) filter on each robot's action at run time, decentralized; no training | **Positive**: see section 6 |
| U4 Dynamic scenes | fixed layouts; new obstacles invisible | k-nearest-obstacle observations, fixed obstacle slots in the critic state, random obstacle spawns during training | **Mixed**: the policy can see new obstacles, but alone it collided more (89%); useful only together with the shield |

### 4.5 The safety shield (U3) — `src/epiplus/safety/cbf_shield.py`

Not a learned model. For each robot and each nearby obstacle or robot it builds a barrier h = |Δp|² − R² (R = sum of radii + 0.02 margin). Because the robots are double integrators (the action is an acceleration), a first-order barrier has no control authority (this is exactly finding F1), so the shield uses the **second-order** condition ḧ + (α₁ + α₂)ḣ + α₁α₂h ≥ 0 with α₁ = α₂ = 4. Each condition is a half-space a·u ≥ b on the robot's own action; the shield projects the policy's action onto these half-spaces (5 cyclic passes) and clips to the actuator box |u| ≤ 1. Robot–robot constraints are shared half-and-half between the pair. If the policy's action is already safe it is left unchanged.

### 4.6 Oscillator ground truth — `src/epiplus/envs/oscillator.py`

Two masses on springs, each controlled by one agent, must keep x₁ ≤ x₂ + 0.02. The exact optimal controller is LQR (from the continuous algebraic Riccati equation, solved with SciPy), plus a CBF safety filter. We use it to test the critic math against exact values and to expose finding F1.

---

## 5. Environments and data — `src/epiplus/envs/ct_mpe.py`

Continuous-time multi-particle environments (CT-MPE), layouts copied from the official scenario files.

| Scenario | Agents | Obstacles | Task |
|---|---|---|---|
| Formation | 3 | 2 | reach a triangle formation |
| Target | 2 | 1 | each reaches its own goal |
| Corridor | 3 | 2 wide walls | pass through a gap |
| Line | 3 | 2 | line up at the far side |
| Cooperative navigation | 3 | 0 | cover 3 landmarks (nearest goal) |

- **Physics:** ṗ = v, v̇ = 2u − 2.5v, integrated with semi-implicit Euler for each Δt. We damp as a rate (per second), as the paper's equation says; the official code damps once per step (finding F2).
- **Action:** 2-D acceleration in [−1, 1]².
- **Observation (policy):** own velocity, position, offset to goal, offsets to obstacles and teammates (14 numbers on Formation).
- **State (critics):** all positions and velocities, obstacle positions, and the time left τ.
- **Cost / constraint:** distance to goal; collision penalty 10 per overlap; constraint = worst gap to any obstacle or robot (safe if ≤ 0).
- **Episode:** 50 decisions over T = 5 s, Δt drawn by splitting 5 s with a Dirichlet distribution (some steps 0.01 s, others 0.3 s).
- **Data:** none collected in advance — the simulator generates every transition during training (about 1.5 million decisions per run).
- **Metrics (paper App. C):** violation rate = share of evaluation episodes with any collision; final and mean distance to goal; cumulative reward; on 100 held-out episodes per seed.

---

## 6. Improvements and results

### 6.1 Our fixes make the paper's method learn (F6, F7)

| Formation, pilot runs (1 seed, 20 test episodes) | Final distance | Collisions |
|---|---|---|
| EPI as published (critics on concatenated observations, no time input, official z_bias), 1,000 episodes | 0.92 | 90% |
| + F6: critics and models on the global state, replay-trained models | 0.81 | 0% |
| + F7: time-left input τ (and z_bias 0.02), 1,000 episodes | **0.39** | **0%** |
| with both fixes, full training (30k episodes, 3 seeds, 100 test episodes) | **0.077** | 4% |

### 6.2 Reproduction: EPI (with our fixes) vs the paper's baselines

3 seeds, 30k episodes, 100 held-out episodes per seed.

| Scenario | Method | Final distance ↓ | Episodes with a collision ↓ |
|---|---|---|---|
| Formation | **EPI** | **0.077 ± 0.087** | 4% |
| | EPI w/o epigraph | 0.156 ± 0.097 | 37% |
| | MAPPO-Lagrangian | 1.395 ± 0.309 | 18% |
| Target | **EPI** | **0.109 ± 0.060** | 42% |
| | EPI w/o epigraph | 0.156 ± 0.042 | 38% |
| | MAPPO-Lagrangian | 1.514 ± 0.254 | 0% (never gets near the goal) |
| Corridor | **EPI** | **0.535 ± 0.173** | 10% |
| | EPI w/o epigraph | 0.965 ± 0.065 | 0% |
| | MAPPO-Lagrangian | 1.433 ± 0.196 | 99% |

The paper's ranking holds: EPI reaches the goal, the baselines do not. But EPI still collides in about 40% of Target episodes, which motivates the shield.

### 6.3 Our shield (U3)

Same trained EPI policies, shield off vs on. Separate stress-test runs (2 seeds for this table).

| Scenario | EPI | EPI + shield (final method) | EPI, tower dropped | EPI + shield, tower dropped | Final distance, off / on |
|---|---|---|---|---|---|
| Formation | 2% | 2.5% | 4.5% | 4% | 0.107 / 0.107 |
| Target | 39.5% | **16.5%** | 52% | **22.5%** | 0.090 / 0.091 |
| Corridor | 13% | **7%** | 30% | **10%** | 0.418 / 0.419 |

The shield more than halves collisions where the policy is unsafe and leaves the distance to the goal unchanged. On Formation, already safe, it changes nothing measurable. It is not a formal guarantee: decisions are discrete and actions are capped at |u| ≤ 1, so collisions do not reach exactly zero.

### 6.4 Each upgrade alone (Formation, 10k episodes)

| Variant | Seeds | Final distance | Collisions | Collisions, tower dropped |
|---|---|---|---|---|
| EPI (all switches off) | 2 | 0.117 | 2% | 6% |
| + U1 ensemble | 2 | 0.030 | 46% | 48% |
| + U2 discrete residual | 1 | 0.313 | 8% | 12% |
| + U4 dynamic scenes | 1 | 0.045 | 89% | 90% |
| all four (EPI+) | 2 | 0.306 | 55% | 55% |

The full four-upgrade package is worse than EPI on standard episodes; that is why our final method uses only the fixes plus the shield.

### 6.5 Other stress tests

- **Process noise (σ = 0.6):** both EPI and EPI+ collide in almost every Formation and Corridor episode. U1 did not fix this within our budget.
- **Fixed decision interval Δt:** start positions are fixed and the policy is deterministic, so each fixed-Δt result is one repeated episode per seed; we do not draw conclusions from it.

---

## 7. Audit of the paper and the official code (F1–F7)

| ID | Finding | Evidence |
|---|---|---|
| F1 | The oscillator's ground-truth CBF never activates: the barrier depends on positions, the control on accelerations, so ∇hᵀB = 0 and the official code silently runs plain LQR. | High-order CBF: violations 4/200 → 0/200 (`tests/test_envs.py`) |
| F2 | The official simulator damps velocity once per step, so its physics change with Δt. | ours damps per second |
| F3 | Smaller mismatches: z range (code 50, paper 10), unstated contact forces, unstated Δt sampling. | logged |
| F4 | z* in the code is a heuristic (V_ret + α·relu(V_cons) + bias), not Eq. 8. | we use the closed form |
| F5 | The VGI target uses the Jacobian of the rate f instead of the transition x′ (drops the identity term). | exact on a linear system; code's form off by > 0.1 |
| F6 | False action links in the learned dynamics dominated the actor gradient. | false-link size 1.87 vs true 2.83; with global state 0.65 |
| F7 | The return critic must know the time left (episodes end at 5 s). | Formation 0.71 → 0.39 at 1,000 episodes, 0 collisions |

Full details: `notes/FINDINGS.md`.

---

## 8. Experiments and compute

| Group | Runs | What | Budget |
|---|---|---|---|
| `main` | 27 | Formation / Target / Corridor × EPI, EPI w/o epigraph, MAPPO-Lag × 3 seeds | 30k episodes |
| `epi_stress` | 9 (6 used) | EPI + 11 stress tests incl. shield and dropped towers | 30k |
| `plus_main` | 9 | all four upgrades, 3 scenarios × 3 seeds, + stress tests | 30k |
| `plus_ablation` | 15 (8 used) | each upgrade alone on Formation | 10k |
| pilots | 10 | debugging runs that found F6 and F7 | 1k–3k |

All training ran on free Kaggle CPU sessions (4 cores, 5 sessions at a time), one CPU thread per run; a 30k-episode run took 2–7 hours. A GPU would not have helped: the networks are tiny and the simulator advances one Δt at a time. Each Kaggle job first runs the full test suite and stops if anything fails.

---

## 9. The presentation, page by page

Open `presentation/site/index.html` (or run the live server, section 11). Keys: ← → move between slides and between presenters' pages; **N** shows presenter notes; **T** switches light/dark. Every number on a chart is read live from `results/summary.json`, embedded in the page.

### Home (`index.html`)

| Slide | What it shows | How to read it / what to click |
|---|---|---|
| Cover | Title, base paper, live **3D drones**: the trained EPI+ policy flying Formation | the drones are the real network running in the browser; drag to orbit |
| Outline | Five presenter cards and the FAQ card | click a card to open that presenter's page |
| Results at a glance | Three numbers computed from the data: ×-closer to goal than MAPPO-Lag; 7 findings; shield collision drop on Target | the honest caveat about U1/U2 is under the cards |

### Member 1 — Problem & theory (`m1.html`)

| Slide | What it shows | Graph / interaction |
|---|---|---|
| 01 The problem | continuous time, hard safety, many agents; paper Eq. 2 | — |
| 02 The base paper | the epigraph idea, Eq. 9 and Lemma 3.1, what the paper reports and admits | — |
| 03 Epigraph trick | **interactive plot**: cyan = V_ret − z, green = V_cons, violet = Ṽ = max of the two, red = penalty value; shaded band = obstacle | drag **z**; tick "show the penalty version" to see the cliff a network cannot fit |
| 04 Value landscape | **3D surface** of the value over the Formation arena (illustrative, built from the real layout) | drag to rotate, scroll to zoom; switch Epigraph / Penalty: the penalty surface has walls |
| FAQ | 4 expected questions | click a question to open its answer |

### Member 2 — Algorithm & audit (`m2.html`)

| Slide | What it shows | Graph / interaction |
|---|---|---|
| 05 Pipeline | **interactive architecture diagram**: Rollout → Outer step (z*) / Models → Critic → Actor | click each block to show its explanation |
| 06 Losses | the three critic losses, z*, the actor loss, and the network table | — |
| 07 Findings | F1–F7 with their evidence | — |
| FAQ | 4 questions | click to open |

### Member 3 — Environment (`m3.html`)

| Slide | What it shows | Graph / interaction |
|---|---|---|
| 08 Live environment | **3D arena**: the trained EPI policy flying the chosen scenario | click the ground to drop a red tower (the base policy cannot see it); change scenario and Δt; drag to orbit |
| 09 Irregular time | **bar chart**: how many decisions fall into each Δt bin in one sampled episode | press "Resample episode" |
| 10 Oscillator (F1) | **line chart** of x₁ − x₂ over time: red = paper's first-order CBF, green = our high-order CBF, dashed = limit 0.02 | move the sliders; with v₁ high and v₂ negative the red line crosses the limit |
| FAQ | 4 questions | click to open |

### Member 4 — Tests & reproduction (`m4.html`)

| Slide | What it shows | Graph / interaction |
|---|---|---|
| 11 Test suite | the real pytest report from a Kaggle job (63/63) and what each test area proves | type in the filter, e.g. "shield" |
| 12 Live code | the shield's projection step as editable JavaScript, with 4 tests | "Insert a bug" → "Run tests" → one fails; "Reset code" |
| 13 Reproduction | **learning curves** over 30k training episodes for EPI, EPI w/o epigraph, MAPPO-Lag; side cards with final numbers | switch scenario and curve (distance / collision rate / reward); lower is better for distance and collisions |
| 14 Summary table | final distance, collision rate, reward for all 9 method × scenario cells; best distance in violet | — |
| FAQ | 4 questions | click to open |

### Member 5 — EPI+ & demo (`m5.html`)

| Slide | What it shows | Graph / interaction |
|---|---|---|
| 15 Our contribution | three cards: fixes (90% → 0%), shield (Target 40% → 17%), U1/U2 rejected; the final-method definition | — |
| 16 Upgrades | U1–U4 and the weakness each one targets | — |
| 17 Stress tests | **bar chart**, EPI (cyan) vs all-four-upgrades EPI+ (violet) per scenario | choose the test (shield / tower dropped / noise / fixed Δt) and the metric (collision rate / final distance); the side card explains each |
| 18 Each upgrade alone | the ablation table (red = worse than EPI) and worked / did-not-work cards | — |
| 19 Live sandbox | two **3D arenas** from the same start: EPI (left) vs EPI + shield, the final method (right; dropdown can switch to all four upgrades) | click either arena to drop a tower into both; raise Δt and noise; red glow = collision, green bubble = shield correction |
| 20 Conclusion | headline table: EPI, EPI + shield, all four upgrades, with towers dropped, distances | lowest collision rate per row in violet |
| FAQ | 5 questions, including "Is the paper's method better than yours?" | click to open |

### Automated demo (`tour.html`)

A 90-second self-running demo with subtitles; "Voice: on" reads them aloud (browser speech). Seven scenes, all with the real trained networks:

1. The task — three drones fly to formation.
2. Continuous time — the same policy with random Δt.
3. Our fixes — the paper's method as published (red, misses the formation and collides) next to our fixed version.
4. Our shield — a tower is dropped near a drone's goal: without the shield the drone flies into it; with it, 0 collisions.
5. Results — the measured collision drops (cards from the data).
6. What did not work — U1 and U2.
7. Summary — the final method.

### Live server (`live.html`)

Shows the **real Python code** running: `scripts/live_server.py` loads the trained PyTorch models from `results/runs/…/model.pt` and steps our Python simulator and CBF shield in real time, streaming the state to 3D drones in the page. Left: EPI; right: EPI + shield, or the paper's method as published. Click the ground to drop a tower into both; the bottom strip shows the Python server log (shield corrections, collisions); each arena shows the Python step time.

---

## 10. Everything we used

| Area | Tool | Used for |
|---|---|---|
| Language | Python 3.12 | everything except the browser |
| Deep learning | PyTorch 2.x (CPU) | all networks and training |
| Numerics | NumPy, SciPy | environments; Riccati solution for the oscillator |
| Data | pandas | aggregating CSV logs |
| Testing | pytest | 63 automated tests |
| Compute | Kaggle notebooks (CPU), Kaggle CLI | all training runs |
| Version control | Git, GitHub | repository |
| Browser 3D | three.js r128 | drones, towers, value surface |
| Browser charts | Chart.js 4.4.1 | all charts |
| Math | MathML | equations on the slides |
| Fonts | Inter, Space Grotesk, JetBrains Mono (Google Fonts) | presentation |
| Voice | Web Speech API | optional narration in the automated demo |
| Live server | Python standard library (`http.server`, threading) | streaming the Python simulation to the page |

**Code map**

| Path | Contents |
|---|---|
| `src/epiplus/algo/epi.py` | EPI and all EPI+ switches |
| `src/epiplus/algo/mappo_lag.py` | MAPPO-Lagrangian baseline |
| `src/epiplus/models/networks.py` | value, dynamics (incl. ensemble), cost and policy networks |
| `src/epiplus/envs/ct_mpe.py` | continuous-time multi-particle environments |
| `src/epiplus/envs/oscillator.py` | oscillator and LQR/CBF ground truth |
| `src/epiplus/safety/cbf_shield.py` | the U3 shield |
| `src/epiplus/eval/runner.py` | rollouts and evaluation metrics |
| `scripts/train.py`, `evaluate.py`, `run_batch.py` | training, stress tests, run groups |
| `scripts/kaggle_run.py`, `notebooks/kaggle_train.ipynb` | Kaggle job launcher and notebook |
| `scripts/aggregate_results.py`, `make_results_md.py` | results summary and tables |
| `scripts/export_demo.py`, `build_deck.py`, `live_server.py` | policy export, presentation build, live server |
| `presentation/site/` | the built presentation |
| `presentation/source/` | its pages, styles, scripts and exported policies |
| `tests/` | the test suite |
| `reference/epi_official/` | the authors' code (MIT), unmodified, for comparison |

---

## 11. How to run

Setup once (CPU only):

```bash
python3 -m venv .venv
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install -e . --no-deps
```

| What | Command |
|---|---|
| Live server (real Python code) + the whole presentation | `.venv/bin/python scripts/live_server.py`, then open http://127.0.0.1:8000/index.html |
| Presentation without the server | open `presentation/site/index.html` (everything works except the Live page) |
| Tests | `.venv/bin/pytest -q` |
| Results tables | `.venv/bin/python scripts/aggregate_results.py && .venv/bin/python scripts/make_results_md.py` |
| Rebuild the presentation | `.venv/bin/python scripts/build_deck.py` |
| One training run (slow on a laptop) | `.venv/bin/python scripts/train.py --algo epi --scenario formation --episodes 3000` |

---

## 12. Limitations and future work

- 2-D multi-particle tasks only; MuJoCo robots are future work.
- The shield assumes known robot dynamics and known obstacle shapes, and is not a formal guarantee with discrete decisions and bounded actions.
- U1 and U2 need tuning (κ, the Δt range) and more seeds.
- More seeds (5+) for the stress and per-upgrade tables.

## 13. Glossary

- **CT-MARL**: continuous-time multi-agent reinforcement learning.
- **CMDP**: constrained Markov decision process.
- **Epigraph form**: rewriting min f subject to g ≤ 0 using a budget variable z, so the value becomes a max of two smooth functions.
- **HJB equation**: Hamilton–Jacobi–Bellman, the continuous-time version of the Bellman equation.
- **PINN**: physics-informed neural network, trained to satisfy a differential equation.
- **VGI**: value-gradient iteration, training the critic's gradient against a one-step target.
- **CBF / HOCBF**: (high-order) control barrier function, a condition on the action that keeps a safety function non-negative.
- **CTDE**: centralized training, decentralized execution.
- **MAPPO-Lagrangian**: multi-agent PPO with a Lagrange multiplier on the safety cost.
- **Violation rate**: share of test episodes with at least one collision.
