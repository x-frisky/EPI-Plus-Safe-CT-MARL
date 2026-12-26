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

- There is one return critic and one constraint critic per agent. (The official code feeds them the concatenation of all agents' observations. We use the paper's global state instead; see F6.)
- One update per episode, on that episode's 50 steps. The constraint critic gets 10 steps per update.
- The task cost is distance-to-goal / 2 (`normal_factor`). Returns are Σ γ^(t_k − t) l_k Δt_k.
- The actor is Gaussian with variance 0.1·I, and it uses the learned constraint cost on the constraint branch.
- Residual f comes from the data: (x′ − x)/Δt.
- Our differences:
  - One shared dynamics model instead of a copy per agent.
  - The dynamics model predicts a residual, x′ = x + Δt·g, instead of x′ directly.
  - Per-agent constraint signal c_i = φ(worst gap of agent i), not a sum over pairs.

## F6 — The actor gradient was dominated by false links in the learned dynamics model

- **What we saw:** In the first pilot runs on Formation, EPI got worse over 1,000 episodes. We decomposed the actor's Hamiltonian gradient using the 500-episode checkpoint:
  - The critic's velocity gradient pointed toward the goal (cosine +0.35).
  - The full actor gradient pointed away from it (cosine −0.38).
  - The part flowing through the true velocity dimensions had ‖g‖ = 0.038 and pointed toward the goal.
  - The part flowing through all other dimensions had ‖g‖ = 0.104 and pointed in a random direction.

  The learned dynamics model had invented action effects on position-like inputs, where in truth actions only change velocity.
- **Why:** The official code feeds the critic and dynamics model the concatenation of all agents' observations (42 dimensions on Formation). That input is highly redundant: relative goal, obstacle and teammate positions all encode the same positions. The actions are also correlated with those inputs, so the model cannot tell what causes what. It also gets only one gradient step on 50 samples per episode.
- **Fix (measured on the learned action Jacobian; the true values are a velocity block of 2.83 and 0 everywhere else):**

  | Setup | Velocity block | False links |
  |---|---|---|
  | Official setup: concatenated observations, 1 step per episode | 2.67 | 1.87 |
  | Plus a replay buffer, 10 steps per episode | 2.64 | 1.58 |
  | Plus the paper's **global state** input (Table 2, "State (d)") | **2.80** | **0.65** |

  We now use `critic_input="state"` and replay-trained models by default.
- **Also:** `z_bias` sets when the actor switches from the goal critic to the safety critic. The return branch is active only while the predicted closest future gap is greater than 2·z_bias. The official 0.2 was tuned for their constraint signal's scale, and with ours it kept agents away from goals that lie within 0.4 of an obstacle. We sweep it in the pilot runs.

## F7 — The return critic needs to know how much time is left

- **What we saw:** We trained the actor with an oracle cost-to-go gradient, keeping the learned dynamics and the same learning rate (`scripts/diag_oracle_actor.py`). The mean distance to goal fell to 0.14 within 500 episodes. With the learned critic, EPI stayed at about 0.7. So the actor update works, and the return critic was the bottleneck.
- **Why:** Episodes end at T = 5 s. The official return target sums costs only until the episode ends, so it depends on how much time is left, but the critic does not see that. Near the end of an episode the target drops toward 0 whatever the state is, and the critic's state gradient becomes noise.
- **What failed:** We tried bootstrapping at the end of the episode (adding γ^τ·V(x_T)). It diverged: the target loss rose to about 30, and z* stuck at z_max. With γ = 0.99 per second the horizon is about 100 s, against 5 s episodes, so the critic ends up mostly feeding on its own estimate.
- **Fix:** We give the critics τ, the time left, as an input. τ decreases at rate 1, so the HJB residual gains the finite-horizon term −∂V/∂τ. The return target then matches what the critic sees.
- **Pilot results** (Formation, 1,000 episodes, 1 seed each). The time-left critic input is the change; z_bias is also varied:

  | Variant | Mean distance | Violation rate |
  |---|---|---|
  | No time input, z_bias 0.2 | 0.81 | 0.00 |
  | No time input, z_bias 0.02 | 0.71 | 0.25 |
  | **Time input, z_bias 0.02** | **0.39** | **0.00** |
  | Time input, z_bias 0.1 | 0.52 | 0.00 |
  | Time input, z_bias 0.2 | 0.74 | 0.00 |

  Our default is now z_bias = 0.02.

## F3 — Smaller code/paper mismatches (logged, not claimed as errors)

- The default `--z_max` is 50 in `algo/main.py`, but the paper's Table 1 gives 0–10 for MPE. We follow the paper.
- The official environment adds soft contact forces between agents and obstacles. The paper does not mention them. We leave them out, so that collisions count only as constraint violations.
- Δt sampling: the official loop samples 50 irregular Δt values per episode from a Dirichlet distribution summing to T = 5 s, which is not stated in the paper. We support this as `sample_dts(mode="dirichlet")`.

## Final outcome (December 2026)

- **F6 + F7 are what make EPI work.** As published, EPI on Formation reached distance 0.92 with 90% collisions after 1,000 episodes (pilot, 1 seed). With global-state critics and replay-trained models (F6) and the time-left input (F7): 0.39 with 0% collisions at the same budget, and 0.08 after 30k episodes (3 seeds).
- **U3 (shield) is the one upgrade that helps.** Collisions on Target 40% → 17%, Corridor 13% → 7%, with a tower dropped mid-episode Target 52% → 23% and Corridor 30% → 10%. Distance to goal unchanged. Formation was already at 2% (3% with the shield).
- **U1 and U2 are negative results.** Alone on Formation (10k episodes), U1 raised collisions from 3% to 47%, and U2 raised the final distance from 0.12 to 0.31. The full four-upgrade package is worse than EPI on standard episodes.
- **Fixed-Δt evaluations are deterministic.** Start positions are fixed and the policy is deterministic, so each fixed-Δt setting is one repeated episode per seed.
