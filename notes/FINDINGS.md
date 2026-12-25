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

## F4 — The official z* is a heuristic, not the paper's Eq. 8 search

- **Where:** `reference/epi_official/algo/epigraph_pinn/epi_pinn_agent.py`, `compute_z_star`.
- **What:** The paper defines z* as the smallest z with max{V_cons, V_ret − z} ≤ 0 (Eq. 8), clipped to [z_min, z_max]. The code instead uses `z* = V_ret + α·relu(V_cons) + z_bias`, and the clipping line is commented out.
- **Our choice:** We implement Eq. 8 in closed form. For a feasible state (V_cons ≤ 0), z* = V_ret, plus the official bias. For an infeasible state, no z satisfies the condition, so z* = z_max (paper App. D.4). Then we clip.
- **Test:** `test_z_star_is_smallest_feasible_z`.

## F5 — The official VGI target is missing the identity term in the Jacobian

- **Where:** Same file, `target_vgi_training`.
- **What:** The value-gradient recursion (Eq. 12) is ∇V(xₜ) = ∇l·Δt + γ^Δt (∂xₜ₊Δₜ/∂xₜ)ᵀ ∇V(xₜ₊Δₜ). The code differentiates the *rate* f = (x′ − x)/Δt instead of the transition x′. That uses ∂f/∂x in place of I + Δt·∂f/∂x, which drops the identity term.
- **Evidence:** For a linear system with an exact quadratic value, the transition version matches exactly. The rate version is off by more than 0.1.
- **Our choice:** `vgi_jacobian="transition"` by default. `"official"` reproduces the code so we can compare the two.
- **Test:** `test_vgi_target_is_exact_for_linear_system_and_quadratic_value`.

## Implementation choices where the paper is silent (we follow the official code)

- The critics take the concatenation of all agents' observations as input. There is one return critic and one constraint critic per agent.
- One update per episode, on that episode's 50 steps. The constraint critic gets 10 steps per update.
- The task cost is distance-to-goal / 2 (`normal_factor`). Returns are Σ γ^(t_k − t) l_k Δt_k.
- The actor is Gaussian with variance 0.1·I, and it uses the learned constraint cost on the constraint branch.
- Residual f comes from the data: (x′ − x)/Δt.
- Our differences:
  - One shared dynamics model instead of a copy per agent.
  - The dynamics model predicts a residual, x′ = x + Δt·g, instead of x′ directly.
  - Per-agent constraint signal c_i = φ(worst gap of agent i), not a sum over pairs.

## F3 — Smaller code/paper mismatches (logged, not claimed as errors)

- The default `--z_max` is 50 in `algo/main.py`, but the paper's Table 1 gives 0–10 for MPE. We follow the paper.
- The official environment adds soft contact forces between agents and obstacles. The paper does not mention them. We leave them out, so that collisions count only as constraint violations.
- Δt sampling: the official loop samples 50 irregular Δt values per episode from a Dirichlet distribution summing to T = 5 s, which is not stated in the paper. We support this as `sample_dts(mode="dirichlet")`.
