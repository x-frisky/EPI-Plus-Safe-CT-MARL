# Findings about the base paper and its official code

Things we discovered while re-implementing EPI (ICLR 2026). Each one is backed by a test, so anyone can check it with `pytest`.

## F1 — The ground-truth CBF in the oscillator experiment never activates

- **Where:** Paper App. C.3 (closed-form safety projection). Official code: `reference/epi_official/continuous_env/didactic/didactic_2.py`, `_cbf_project`.
- **What:** The barrier is h(x) = 0.02 − (x1 − x2). It depends only on the positions, but the control u enters through the accelerations. So a(x) = ∇hᵀB = **0 for every state**, which means the first-order condition ∇hᵀ(Ax + Bu) ≥ −αh cannot be changed by u. The official code catches this in a "shouldn't happen" branch and returns plain LQR.
- **Consequence:** The paper's "Ground Truth" in Fig. 8 is unconstrained LQR. It only looks safe because the test starts from the symmetric state x0 = (1, 0, 1, 0), where x1 = x2 holds for the whole run.
- **Our fix:** A high-order CBF for relative degree 2: ψ₁ = ḣ + α₁h, and we require ψ̇₁ + α₂ψ₁ ≥ 0. This gives a(x) = ∇hᵀAB ≠ 0.
- **Evidence:** Over 200 random safe starts, the paper's version violates the constraint in 4 runs and ours in 0.
- **Tests:** `test_paper_first_order_cbf_is_degenerate`, `test_hocbf_ground_truth_is_safe_where_paper_version_is_not`.
- **Link to EPI+:** This is the same relative-degree-2 issue that our U3 safety shield must handle for MPE agents, which are double integrators too.

## F2 — The official continuous-time MPE physics depend on Δt

- **Where:** `reference/epi_official/continuous_env/multiagent/core.py`, `integrate_state_continuous`.
- **What:** The paper (App. C.1) states v̇ = f/m − damping·v. The code instead does `v *= (1 − 0.25)` **once per step, whatever Δt is**. A run with Δt = 0.05 damps twice as often per second as a run with Δt = 0.1, so the physical system changes with the time step.
- **Consequence:** Part of the reported Δt sensitivity (paper App. D.3, Fig. 12) may come from the simulator changing, not only from the learning method.
- **Our fix:** `damping_mode="per_time"` (our default) applies damping as a rate, which is consistent with the paper's equation. `damping_mode="per_step"` reproduces the official behaviour so we can compare the two.
- **Tests:** `test_dt_consistency_per_time_damping`, `test_official_per_step_damping_is_dt_dependent`.

## F3 — Smaller code/paper mismatches (logged, not claimed as errors)

- The default `--z_max` is 50 in `algo/main.py`, but the paper's Table 1 gives 0–10 for MPE. We follow the paper.
- The official environment adds soft contact forces between agents and obstacles. The paper does not mention them. We leave them out, so that collisions count only as constraint violations.
- Δt sampling: the official loop samples 50 irregular Δt values per episode from a Dirichlet distribution summing to T = 5 s, which is not stated in the paper. We support this as `sample_dts(mode="dirichlet")`.
