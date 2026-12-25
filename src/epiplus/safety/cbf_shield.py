"""U3: decentralized high-order CBF safety shield for CT-MPE agents.

Each agent is a double integrator with damping (envs/ct_mpe.py):
    p_dot = v,   v_dot = s u - d v        (s = sensitivity, d = damping rate)
For agent i and a disc o (obstacle or other agent) with relative position dp and
relative velocity dv, the barrier
    h = ||dp||^2 - (r_i + r_o + margin)^2
has relative degree 2 in u (same issue as finding F1), so we use a high-order CBF:
    h_dot  = 2 dp . dv
    h_ddot = 2 ||dv||^2 + 2 dp . (a_i - a_o)
    require  h_ddot + (a1 + a2) h_dot + a1 a2 h >= 0
which is affine in u_i:   (2 s dp) . u_i >= b.
For agent-agent pairs each agent takes half of the required correction (decentralized,
each agent uses only positions/velocities it can sense).
Several constraints are handled by cyclic projection (a few passes over the half-spaces),
then the action is clipped to [-1, 1]. The nominal action is unchanged whenever it is
already safe, so the shield only acts near obstacles.
"""

from __future__ import annotations

import numpy as np


class CBFShield:
    def __init__(self, sensitivity: float = 2.0, damping: float = 2.5, alpha1: float = 4.0,
                 alpha2: float = 4.0, margin: float = 0.02, passes: int = 5,
                 agent_agent: bool = True):
        self.s, self.d = sensitivity, damping
        self.a1, self.a2 = alpha1, alpha2
        self.margin, self.passes = margin, passes
        self.agent_agent = agent_agent

    def constraints(self, env, i: int):
        """List of (a, b) with a . u_i >= b for agent i."""
        p, v = env.pos[i], env.vel[i]
        ri = env.radii[i]
        out = []
        acc_drift_i = -self.d * v                    # a_i = s u_i + acc_drift_i

        def add(dp, dv, r, share, acc_other):
            R = ri + r + self.margin
            h = dp @ dp - R * R
            hd = 2 * dp @ dv
            # h_ddot = 2|dv|^2 + 2 dp.(s u_i + acc_drift_i - acc_other)
            a = 2 * self.s * dp
            b = -(2 * dv @ dv + 2 * dp @ (acc_drift_i - acc_other) + (self.a1 + self.a2) * hd
                  + self.a1 * self.a2 * h)
            out.append((a, share * b if b > 0 else b))

        for k in range(len(env.obstacles)):
            add(p - env.obstacles[k], v, env.obstacle_radii[k], 1.0, np.zeros(2))
        if self.agent_agent and env.sc.agent_agent_constraint:
            for j in range(env.n):
                if j != i:
                    add(p - env.pos[j], v - env.vel[j], env.radii[j], 0.5, -self.d * env.vel[j])
        return out

    def filter_agent(self, env, i: int, u_nom: np.ndarray) -> np.ndarray:
        cons = self.constraints(env, i)
        u = np.asarray(u_nom, dtype=float).copy()
        for _ in range(self.passes):
            changed = False
            for a, b in cons:
                aa = a @ a
                if aa < 1e-12:
                    continue
                slack = a @ u - b
                if slack < 0:
                    u = u + (-slack / aa) * a
                    changed = True
            u = np.clip(u, -1.0, 1.0)
            if not changed:
                break
        return u

    def __call__(self, env, actions: np.ndarray) -> np.ndarray:
        return np.stack([self.filter_agent(env, i, actions[i]) for i in range(env.n)])

    def is_active(self, env, actions: np.ndarray, tol: float = 1e-9) -> np.ndarray:
        return np.abs(self(env, actions) - actions).max(axis=1) > tol


def shielded(policy, env, shield: CBFShield):
    """Wrap policy(obs, dt, explore) so its actions go through the shield for `env`."""
    def pol(obs, dt, explore):
        return shield(env, policy(obs, dt, explore))
    return pol
