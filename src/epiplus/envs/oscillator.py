"""Constrained coupled oscillator (EPI paper, App. C.3) with exact ground truth.

Two agents, each controls one mass of a spring-damper pair:
    x_i_dot = v_i,    v_i_dot = -k x_i - b v_i + u_i,    k = 1.0, b = 0.5
Normalized actions u~_i in [-1, 1] map to u_i = u_max * u~_i with u_max = 10.
Semi-implicit Euler (as in the paper and the official code):
    v <- v + (-k x - b v + u) dt,   x <- x + v dt
Stage cost  l(x, u) = x1^2 + x2^2 + lambda_c (x1 - x2)^2 + beta (u1^2 + u2^2)
with lambda_c = 2.0 and beta = 0.01. Training reward r = -l / 30.
Hard state constraint  x1 <= x2 + 0.02  (penalty -10 when violated).

Ground truth (App. C.3): unconstrained LQR from the continuous-time Riccati equation,
then a closed-form CBF projection onto  a(x)^T u >= b(x),  then clipping to u_max.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import solve_continuous_are

K_SPRING, B_DAMP = 1.0, 0.5
LAMBDA_C, BETA = 2.0, 0.01
U_MAX = 10.0
MARGIN = 0.02
HORIZON = 30


def system_matrices():
    k, b = K_SPRING, B_DAMP
    A = np.array([[0, 1, 0, 0],
                  [-k, -b, 0, 0],
                  [0, 0, 0, 1],
                  [0, 0, -k, -b]], dtype=float)
    B = np.array([[0, 0], [1, 0], [0, 0], [0, 1]], dtype=float)
    Q = np.array([[1 + LAMBDA_C, 0, -LAMBDA_C, 0],
                  [0, 0, 0, 0],
                  [-LAMBDA_C, 0, 1 + LAMBDA_C, 0],
                  [0, 0, 0, 0]], dtype=float)
    R = BETA * np.eye(2)
    return A, B, Q, R


def stage_cost(x: np.ndarray, u: np.ndarray) -> float:
    """l(x,u) with physical u. Equals x^T Q x + u^T R u."""
    x1, _, x2, _ = x
    return float(x1 ** 2 + x2 ** 2 + LAMBDA_C * (x1 - x2) ** 2 + BETA * (u[0] ** 2 + u[1] ** 2))


def barrier(x: np.ndarray) -> float:
    """h(x) = 0.02 - (x1 - x2); safe iff h >= 0."""
    return MARGIN - (x[0] - x[2])


class LQRGroundTruth:
    """Exact unconstrained LQR + closed-form CBF safety projection.

    FINDING (see tests/test_envs.py): h(x) = 0.02 - (x1 - x2) depends only on positions,
    while u enters through the velocities, so h has relative degree 2 and the paper's
    first-order condition  grad_h^T (Ax + Bu) >= -alpha h  has  a(x) = grad_h^T B = 0.
    u cannot change h_dot, the projection is degenerate, and the official code falls
    back to plain LQR ("shouldn't happen" branch). So the paper's ground truth never
    enforces the constraint.

    mode="first_order": paper-faithful (degenerate -> returns LQR, like the official code)
    mode="hocbf":       our fix, a high-order CBF for relative degree 2:
        psi1 = h_dot + a1 h,   require  psi1_dot + a2 psi1 >= 0
        <=>  grad_h^T A (A x + B u) + (a1 + a2) grad_h^T A x + a1 a2 h >= 0
    which is affine in u with a(x) = grad_h^T A B != 0.
    """

    def __init__(self, alpha: float = 5.0, use_r_metric: bool = True, mode: str = "first_order",
                 alpha2: float | None = None):
        self.A, self.B, self.Q, self.R = system_matrices()
        self.P = solve_continuous_are(self.A, self.B, self.Q, self.R)
        self.K = np.linalg.solve(self.R, self.B.T @ self.P)       # K = R^-1 B^T P
        self.alpha = alpha
        self.alpha2 = alpha if alpha2 is None else alpha2
        self.mode = mode
        self.W = self.R if use_r_metric else np.eye(2)
        self.grad_h = np.array([-1.0, 0.0, 1.0, 0.0])

    def u_lqr(self, x: np.ndarray) -> np.ndarray:
        return -self.K @ x

    def constraint_coeffs(self, x: np.ndarray):
        """Return (a, b) of the affine safety condition a^T u >= b."""
        A, B, g = self.A, self.B, self.grad_h
        if self.mode == "first_order":
            return g @ B, -(g @ (A @ x)) - self.alpha * barrier(x)
        if self.mode == "hocbf":
            a1, a2 = self.alpha, self.alpha2
            gA = g @ A
            a = gA @ B
            b = -(gA @ (A @ x)) - (a1 + a2) * (gA @ x) - a1 * a2 * barrier(x)
            return a, b
        raise ValueError(self.mode)

    def psi1(self, x: np.ndarray) -> float:
        """HOCBF first-level barrier psi1 = h_dot + a1 h. The HOCBF keeps a state safe
        only if it starts with h >= 0 and psi1 >= 0."""
        return float(self.grad_h @ (self.A @ x) + self.alpha * barrier(x))

    def cbf_project(self, x: np.ndarray, u_nom: np.ndarray) -> np.ndarray:
        """min 1/2 (u-u_nom)^T W (u-u_nom)  s.t.  a^T u >= b  (closed form)."""
        a, b = self.constraint_coeffs(x)
        if a @ u_nom >= b:
            return u_nom
        Winv_a = np.linalg.solve(self.W, a)
        denom = a @ Winv_a
        if denom <= 1e-12:          # degenerate: same fallback as the official code
            return u_nom
        tau = (b - a @ u_nom) / denom
        return u_nom + tau * Winv_a

    def action(self, x: np.ndarray) -> np.ndarray:
        """Physical ground-truth control u_GT(x)."""
        return np.clip(self.cbf_project(x, self.u_lqr(x)), -U_MAX, U_MAX)

    def value_quadratic(self, x: np.ndarray) -> float:
        """Unconstrained infinite-horizon LQR value x^T P x."""
        return float(x @ self.P @ x)


class CoupledOscillator:
    """Two-agent environment. Actions are normalized to [-1, 1]."""

    n_agents = 2
    obs_dim = 4      # each agent sees the full 4-D state (as in the official code)
    act_dim = 1

    def __init__(self, x0=(1.0, 0.0, 1.0, 0.0), horizon: int = HORIZON):
        self.x0 = np.asarray(x0, dtype=float)
        self.horizon = horizon
        self.reset()

    def reset(self, x0=None) -> np.ndarray:
        self.x = (self.x0 if x0 is None else np.asarray(x0, float)).copy()
        self.steps = 0
        return self.x.copy()

    def step(self, action: np.ndarray, dt: float = 0.05):
        u = np.clip(np.asarray(action, float).reshape(2), -1.0, 1.0) * U_MAX
        x1, v1, x2, v2 = self.x
        v1 = v1 + (-K_SPRING * x1 - B_DAMP * v1 + u[0]) * dt
        x1 = x1 + v1 * dt
        v2 = v2 + (-K_SPRING * x2 - B_DAMP * v2 + u[1]) * dt
        x2 = x2 + v2 * dt
        self.x = np.array([x1, v1, x2, v2])
        self.steps += 1
        cost = stage_cost(self.x, u)
        violated = bool(self.x[0] > self.x[2] + MARGIN)
        info = {"cost": cost, "reward": -cost / 30.0, "penalty": -10.0 if violated else 0.0,
                "violated": violated, "c_value": -barrier(self.x), "u": u}
        done = self.steps >= self.horizon
        return self.x.copy(), info, done


def rollout_ground_truth(x0, dt: float = 0.05, horizon: int = HORIZON,
                         gamma: float = 0.99, alpha: float = 5.0, mode: str = "first_order"):
    """Roll out u_GT and return states, actions, and the discounted cumulative cost
    from every visited state (the paper's ground-truth value for Fig. 8)."""
    gt = LQRGroundTruth(alpha=alpha, mode=mode)
    env = CoupledOscillator(x0=x0, horizon=horizon)
    xs, us, costs = [env.x.copy()], [], []
    done = False
    while not done:
        u = gt.action(env.x)
        x, info, done = env.step(u / U_MAX, dt)
        xs.append(x); us.append(info["u"]); costs.append(info["cost"] * dt)
    disc = gamma ** dt
    values = np.zeros(len(costs) + 1)
    for t in reversed(range(len(costs))):
        values[t] = costs[t] + disc * values[t + 1]
    return np.array(xs), np.array(us), values
