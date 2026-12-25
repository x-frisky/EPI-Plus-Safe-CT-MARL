# Project Plan — EPI+ : Improving Safe Continuous-time Multi-Agent RL

**Base paper (only source we use):** Wang, Zhang, Pu, Li, Qureshi — *Safe Continuous-time Multi-Agent Reinforcement Learning via Epigraph Form*, ICLR 2026 (Purdue).
File: `paper/EPI_ICLR2026_official_proceedings.pdf` · OpenReview `U6z5Y1htbe` · official code: github.com/Wangxuefeng1024/Safe-Continuous-time-Multi-Agent-Reinforcement-Learning-via-Epigraph-Form (MIT)

Status: **Plan approved. P0 (setup) done:** `.venv` with torch 2.16 CPU, package skeleton, official code in `reference/epi_official/`, CPU benchmark run. **Next: P1 (environments).**

Setup for every member:
```bash
python3 -m venv .venv && .venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install -r requirements.txt && .venv/bin/pip install -e . --no-deps
.venv/bin/pytest -q
```

Note from reading the official code: its default `--z_max` is 50, while the paper's Table 1 says 0–10 for MPE. We follow the paper and log this mismatch.

---

## 1. The paper in one page

**Problem.** Several robots/agents must reach goals while never colliding (with obstacles or each other). Two difficulties:
1. Real robots act in **continuous time** with irregular decision intervals Δt. Normal RL (Bellman, fixed step) degrades there.
2. Continuous-time RL learns values with the **HJB equation** using a physics-informed neural net (PINN). A collision constraint makes the value function **discontinuous**, and PINNs cannot fit jumps.

**Idea — epigraph form.** Add a cost-budget variable z and split the value into two smooth parts:
- `V_ret(x)` = discounted future cost, `V_cons(x)` = worst future constraint value (sup c(x(τ)))
- Combined value `Ṽ(x, z*) = max{ V_cons(x), V_ret(x) − z* }` (Eq. 9) is continuous → PINN-friendly.
- Constrained value `v(x) = min{ z : V(x,z) ≤ 0 }` (Lemma 3.1).

**Algorithm EPI (Alg. 1).**
1. Roll out the decentralized policies with random decision times Δt.
2. **Outer step:** a 1-D search finds the smallest feasible z* along the rollout (Eq. 8), clipped to [z_min, z_max]. Networks stay z-independent → no root-finding at execution.
3. Fit a **dynamics net** f_ξ(x,u,Δt) and a **cost net** l_φ(x,u,Δt) by regression (Eq. 17).
4. **Inner step (critic):** `L = λ_res·L_Residual (HJB PDE, Eq. 10) + λ_tgt·L_Target (rollout anchor, Eq. 11) + λ_vgi·L_VGI (value-gradient recursion, Eq. 12)`.
5. **Actor:** minimize the epigraph advantage `A = max{ c(x) − Ṽ, ∇ₓṼ·f_ξ − ∂_zṼ·l_φ + ln γ·Ṽ }` (Eq. 18–19). CTDE: each actor sees local obs + Δt.

**Theory.** Epigraph HJB has a unique viscosity solution (Thm 3.3); epigraph Bellman operator is a contraction (A.5).

**Experiments.** Safe continuous-time MPE: Corridor, Formation, Line, Target, Cooperative Navigation, Predator–Prey (2–3 agents, 0–2 obstacles, 2-D acceleration actions). Safe multi-agent MuJoCo (HalfCheetah, Ant with walls). A coupled-oscillator toy with exact LQR ground truth.
Baselines: MACPO, MAPPO-Lag, SAC-Lag, EPPO, CBF. Metrics: cumulative reward, **violation rate** over 100 eval episodes, distance to target.
Setup: 30,000 episodes × 50 steps, seeds 113–120, on 4×A5000 + 8×A6000 GPUs.

## 2. Weaknesses the paper itself admits (our improvement targets)

| # | Evidence in the paper | What goes wrong |
|---|---|---|
| W1 | App. D.2, Fig. 11 | Mid/high noise (σ² = 0.5, 1.0) → "unstable or even failed policies"; *"does not incorporate explicit uncertainty modeling"* |
| W2 | App. D.3, Fig. 12 | Distance to target grows as Δt grows (0.03 → 0.15) because Residual/VGI losses use first-order local approximations |
| W3 | Fig. 3, 6 | Violation rate is low but **not zero** — safety is only learned, never guaranteed |
| W4 | Fig. 9, App. D.4 | Results are sensitive to z; z* sits at the clip bound z_max for a long time early in training |
| W5 | App. C | Fixed obstacle layouts and fixed agent counts (2–3); no obstacles appearing mid-episode |

## 3. Our method: EPI+ (four upgrades)

Each upgrade is a switch, so every result is a clean ablation: EPI vs EPI + upgrade.

**U1 — Uncertainty-aware EPI (targets W1).**
Replace the single dynamics net with an ensemble of K = 5. In the actor advantage, use a pessimistic Hamiltonian `∇ₓṼ·f̄ + κ·‖∇ₓṼ‖·σ_f`, where f̄ is the ensemble mean and σ_f its spread. Also train on noisy transitions.
→ *Claim to test:* lower violation rate and cost than EPI at σ² = 0.5 and 1.0.

**U2 — Δt-consistent critic (targets W2).**
Replace the first-order terms in L_Residual and L_VGI with the discrete form that matches the simulator: semi-implicit Euler, the exact γ^Δt factor, and n-step rollout targets. Train with Δt drawn from a wider range.
→ *Claim:* the curve of distance to target vs Δt (0.03–0.20) stays flat where EPI's rises.

**U3 — Execution-time safety shield (targets W3).**
Add a decentralized CBF-QP filter on each agent's action. Agents are double integrators, so the barrier needs a second-order (high-order) CBF: h = ‖pᵢ − pⱼ‖² − (rᵢ + rⱼ + margin)². We use the closed-form projection for one constraint (the same formula as the paper's App. C.3), and sequential projection when there are several. The barrier comes from known geometry, not a learned one. That is the difference from the paper's CBF baseline, which uses a learned ∇B.
→ *Claim:* violation rate drops to about 0 while cost stays close to EPI's.

**U4 — Dynamic and scalable scenes (targets W5).**
- Observations hold the k nearest obstacles and agents, with padding. This lets one policy handle new obstacles and N = 3 → 6 agents.
- Train with randomized obstacle layouts.
- Test with obstacles that appear mid-episode.

→ *Claim:* higher success rate and fewer violations than EPI when obstacles appear suddenly.

(Optional **U5**, for W4: adaptive z-range. Track z* with an exponential moving average and set z_max automatically, with no hand-tuned range per task. Do this only if time allows.)

## 4. Scope that fits our laptop

The laptop has 4 CPU cores, 7 GB RAM and **no GPU**. Torch is not installed yet.

- **In scope:**
  - Continuous-time MPE scenarios Target, Formation, Corridor, Line, Cooperative Navigation.
  - The coupled oscillator, which has exact ground truth. This is ideal for correctness tests.
- **Out of scope:** multi-agent MuJoCo. It is too heavy on CPU and is a stretch goal only.
- **Budget (measured in P0, `results/benchmark_p0.json`):**
  - A cost model of the official loop takes **0.12 s per episode with 3 agents** and 0.25 s with 6, on 1 thread. The paper's full 30k episodes is therefore about **1 h per run** with 3 agents. Using 4 threads makes it *slower* (0.25 s), so we run **1 thread per run and 4 runs in parallel**.
  - The real algorithm will cost more (z* search, the min over u, a 5-model ensemble for U1). We assume up to 3×, so about 3 h per run.
  - **Plan:** use the paper's full 30k episodes with **3 seeds** on the main results (Target, Formation, Corridor). Use 10k episodes for the sweeps (noise, Δt, ablations) and for Line and Cooperative Navigation. A batch of 4 parallel runs finishes overnight.
- **Baselines we run:**
  - EPI, our clean re-implementation.
  - EPI without the epigraph term (penalty only). This is the paper's own ablation.
  - MAPPO-Lagrangian, the most common safe-MARL baseline.
  - CBF-only: a nominal go-to-goal controller plus our shield.

  The other baselines (MACPO, SAC-Lag, EPPO) are omitted for time. We cite the paper's figures for them.
- **Honesty rule:** we report our measured numbers with mean ± std over seeds. Where our EPI does not match the paper (for example because of the smaller budget), we say so.

## 5. Code layout (all in this folder)

```
src/epiplus/
  envs/        ct_mpe.py (continuous-time MPE: scenarios, Δt step, noise, dynamic obstacles), oscillator.py
  models/      networks.py (actor, V_ret, V_cons, dynamics ensemble, cost net)
  algo/        epi.py (outer z*, critic losses, actor), epi_plus.py (U1–U4 switches), mappo_lag.py
  safety/      cbf_shield.py (HOCBF closed form + sequential projection)
  eval/        metrics.py (violation rate, cost, dist-to-target), runner.py
  export/      to_json.py (policy weights → JSON for the browser demo)
scripts/       train.py, evaluate.py, sweep_noise.py, sweep_dt.py, make_figures.py
configs/       *.yaml per scenario
results/       csv + figures (generated)
tests/         pytest suite (section 6)
presentation/  index.html (single file) + demo assets
reference/     official repo (read-only, for checking details)
```

Stack: Python 3.12, PyTorch (CPU), NumPy, pytest, matplotlib, PyYAML. Plain NumPy envs (no old gym==0.10.5).

## 6. Test cases (pytest)

| Area | Test |
|---|---|
| Env | Δt scaling: two steps of Δt/2 ≈ one step of Δt (within an error tolerance) · collision flag fires exactly on overlap · noise with σ = 0 is deterministic · seeds are reproducible |
| Epigraph math | `Ṽ = max(V_cons, V_ret − z)` on hand-made values · z* search returns the smallest feasible z · z* respects clipping · Lemma 3.1 on a 1-D toy |
| Losses | Residual is 0 on an analytic value function · the VGI target matches a finite-difference gradient · target-loss sign and shape |
| Oscillator | Our LQR matches `scipy.linalg.solve_continuous_are` · after training, the EPI critic is close to ground truth (tolerance) |
| CBF shield | Output satisfies the HOCBF inequality · returns the nominal action unchanged when already safe · 1,000 random scenes give 0 collisions |
| EPI+ switches | With all switches off, EPI+ reduces exactly to EPI (same outputs) |
| Export | The JS forward pass of the exported policy equals torch to 1e-5 (run through node, or a Python reimplementation of the JS math) |
| Smoke | 20-episode training run per scenario finishes and the loss is finite |

## 7. Experiments → slides

1. **Reproduction:** EPI vs penalty-only vs MAPPO-Lag vs CBF-only on 4 MPE tasks, showing reward curves and cost-vs-violation scatter plots. These correspond to the paper's Fig. 2 and 3.
2. **Critic ablation** (no Residual, no VGI, no Target), corresponding to Fig. 5.
3. **Oscillator ground-truth check**, corresponding to Fig. 8.
4. **U1 noise sweep** σ² ∈ {0, 0.1, 0.5, 1.0}, EPI vs EPI+U1, corresponding to Fig. 11.
5. **U2 Δt sweep** {0.03, 0.05, 0.1, 0.15, 0.2}, corresponding to Fig. 12.
6. **U3 shield:** violation rate and cost with the shield on and off.
7. **U4 dynamic scenes:** obstacles spawn mid-episode, and the agent count rises from N = 3 to 6.
8. **Full EPI+ vs EPI** summary table: our "what we improved" slide.

## 8. Interactive HTML presentation (single file)

- **Shell:**
  - Keyboard slide navigation.
  - A member tag and timer on every slide.
  - `N` toggles presenter notes. `S` opens a speaker window, synced through BroadcastChannel.
  - Light and dark themes.
- **Live demo (the centrepiece):**
  - The continuous-time MPE is ported to JavaScript. The **actual trained policies**, exported to JSON, run inside the browser.
  - **Split screen:** EPI on the left, EPI+ on the right, with the same seed on both sides.
  - Controls: click to drop an obstacle mid-run, a noise σ slider, a Δt slider, a shield toggle and an agent-count selector.
  - Live counters: collisions, violation rate, distance to target, z*.
- **3D:** a three.js view of the same scene, with agents drawn as quadrotor drones. A 3D surface shows V_cons and V_ret, with the max() "fold" visible.
- **Interactive math:** an epigraph diagram where a z slider shows which branch is active. A CBF projection diagram has a draggable action vector.
- **Live charts:** Chart.js plots of our real CSV results (curves, sweeps, scatter), with toggles.
- **Code and tests:** editable snippets (shield, z* search) that run in the browser, plus an embedded pytest report with per-test details.
- **Libraries:** pinned from a CDN. A fully offline mode works without Pyodide.

## 9. Team split (5 members)

| Member | Code ownership | Slides (about 3–4 each) | Live element they present |
|---|---|---|---|
| **M1 — Problem & theory** | Epigraph math, z* search, oscillator + LQR ground truth | Problem, why continuous time, why safety breaks HJB, epigraph form | 3D value surface and epigraph z-slider diagram |
| **M2 — Base algorithm** | `epi.py` (critic losses, actor), networks | EPI architecture, the three critic losses, actor advantage | Interactive architecture/pipeline diagram |
| **M3 — Environments & data** | `ct_mpe.py` (scenarios, Δt, noise, dynamic obstacles), JS env port | Environments, agents, observations and actions, costs, metrics | 3D drone scene and scenario explorer |
| **M4 — Testing & reproduction** | pytest suite, MAPPO-Lag baseline, reproduction runs | Test strategy, reproduction results vs the paper | Runnable code snippets and pytest report |
| **M5 — EPI+ & demo** | U1–U4, sweeps, policy export, split-screen demo | Weaknesses → our upgrades → results table | Live split-screen sandbox (dropping obstacles mid-run) |

## 10. Phases (dates set once we know the deadline)

| Phase | Output | Owner(s) |
|---|---|---|
| P0 Setup | venv, torch CPU, repo skeleton, timing benchmark, official code cloned to `reference/` | M4 |
| P1 Environments | CT-MPE (5 scenarios) + oscillator + env tests | M3, M1 |
| P2 EPI reproduction | EPI + penalty-only + MAPPO-Lag; training runs; matches the paper's trends | M2, M4 |
| P3 EPI+ | U3 shield first (fastest win), then U2, U1, U4; ablations | M5, M1 |
| P4 Experiments | Sweeps, 3 seeds, figures, CSVs | All |
| P5 Presentation | Single-file HTML, JS demo with exported weights, rehearsal | M5 lead, all slides |

## 11. Risks

- **The re-implementation underperforms the paper** because of the smaller budget. Mitigation: compare trends, not absolute numbers, and state the budget clearly.
- **CPU training is slow.** Mitigation: the Phase 0 benchmark, smaller scenarios first, seeds running in parallel.
- **The official code may differ from the paper.** Treat the paper as the spec and the code as a reference only.
- **U1 or U2 may not beat EPI.** We report that honestly. U3 (the shield) is the guaranteed win.

## 12. Decisions needed from the team

1. Which upgrades to commit to: U1, U2, U3, U4, and optionally U5.
2. Which scenarios to use: all 5 MPE tasks, or 3 (Target, Formation, Corridor) to save compute.
3. Which baselines to run: EPI, penalty-only, MAPPO-Lag, CBF-only. Add SAC-Lag?
4. Team roles: keep the table in section 9, or reassign. Member names for the slides.
5. Deadline and presentation length (minutes per member).
6. Whether to install PyTorch (CPU) and clone the official repo into `reference/` now.
