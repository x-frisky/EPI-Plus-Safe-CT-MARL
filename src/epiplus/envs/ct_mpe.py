"""Continuous-time safe multi-particle environment (CT-MPE).

Follows Appendix C.1 of the EPI paper (ICLR 2026) and the scenario layouts in the
official code (reference/epi_official/continuous_env/multiagent/scenarios/).

Dynamics (paper, App. C.1):   p_dot = v,   v_dot = f/m - damping * v,
integrated with semi-implicit Euler using the caller's step size dt:
    v <- v + (f/m - damping * v) * dt
    p <- p + v * dt
where f = sensitivity * u and u in [-1, 1]^2 is the agent's action.

Differences from the official code, on purpose:
  * damping_mode="per_time" (default) applies damping as a *rate* (per second), so the
    physics are the same whatever dt is. The official code multiplies v by (1 - 0.25)
    once per step, which makes the physics depend on dt. damping_mode="per_step"
    reproduces the official behaviour.
  * No soft contact forces: a collision is a pure constraint violation, so the safety
    metrics measure the policy, not the physics engine pushing agents apart.
  * Obstacles can be added mid-episode (for our U4 dynamic-obstacle experiments).

Costs (paper, App. C.1 and C):
  * task cost  l_i = ||p_i - g_i||                 (dense goal reward is -l_i)
  * collision penalty kappa_i = 10 per overlap      (agent-obstacle, agent-agent)
  * constraint c(x) = max over pairs of (r_a + r_b - ||p_a - p_b||);
    the safe set is F = {x : c(x) <= 0}.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

ARENA = 1.0  # positions are clipped to [-ARENA, ARENA] like the official code


@dataclass
class Scenario:
    name: str
    agent_starts: np.ndarray          # (N, 2)
    goals: np.ndarray                 # (G, 2); fixed per-agent goals unless nearest_goal
    obstacles: np.ndarray             # (M, 2)
    obstacle_radii: np.ndarray        # (M,)
    agent_radius: float
    agent_agent_constraint: bool = True
    nearest_goal: bool = False        # Cooperative Navigation: goal = nearest landmark
    start_jitter: float = 0.0         # random offset added to starts at reset

    @property
    def n_agents(self) -> int:
        return len(self.agent_starts)


def _arr(x):
    return np.asarray(x, dtype=np.float64)


def make_scenario(name: str, start_jitter: float = 0.0) -> Scenario:
    """Layouts copied from the official scenario files."""
    name = name.lower()
    if name == "target":
        return Scenario(
            "target",
            agent_starts=_arr([[0.50, -0.50], [0.00, -0.50]]),
            goals=_arr([[0.00, 0.80], [0.80, 0.80]]),
            obstacles=_arr([[0.50, 0.50]]),
            obstacle_radii=_arr([0.05]),
            agent_radius=0.02,
            start_jitter=start_jitter,
        )
    if name == "formation":
        return Scenario(
            "formation",
            agent_starts=_arr([[0.00, 0.60], [-0.60, -0.60], [0.60, -0.60]]),
            goals=_arr([[0.43, 0.35], [0.00, -0.39], [-0.43, 0.35]]),
            obstacles=_arr([[0.00, 0.00], [-0.60, 0.00]]),
            obstacle_radii=_arr([0.07, 0.07]),
            agent_radius=0.05,
            start_jitter=start_jitter,
        )
    if name == "line":
        return Scenario(
            "line",
            agent_starts=_arr([[0.50, -0.50], [-0.50, -0.50], [0.00, -0.50]]),
            goals=_arr([[0.00, 0.80], [0.80, 0.80], [-0.80, 0.80]]),
            obstacles=_arr([[-0.20, 0.00], [0.50, 0.50]]),
            obstacle_radii=_arr([0.05, 0.05]),
            agent_radius=0.02,
            start_jitter=start_jitter,
        )
    if name == "corridor":
        return Scenario(
            "corridor",
            agent_starts=_arr([[-0.38, -0.35], [0.30, -0.50], [0.03, -0.24]]),
            goals=_arr([[0.30, 0.70], [-0.30, 0.65], [0.09, 0.82]]),
            obstacles=_arr([[-0.40, 0.15], [0.40, 0.15]]),
            obstacle_radii=_arr([0.30, 0.30]),
            agent_radius=0.05,
            start_jitter=start_jitter,
        )
    if name in ("coop_nav", "cooperative_navigation", "simple_spread"):
        return Scenario(
            "coop_nav",
            agent_starts=_arr([[-0.60, -0.60], [0.00, -0.60], [0.60, -0.60]]),
            goals=_arr([[-0.50, 0.50], [0.00, 0.70], [0.50, 0.50]]),
            obstacles=np.zeros((0, 2)),
            obstacle_radii=np.zeros(0),
            agent_radius=0.05,
            nearest_goal=True,
            start_jitter=start_jitter if start_jitter else 0.2,
        )
    raise ValueError(f"unknown scenario {name!r}")


SCENARIOS = ("target", "formation", "line", "corridor", "coop_nav")


def sample_dts(rng: np.random.Generator, n_steps: int, mode: str = "dirichlet",
               t_total: float = 5.0, low: float = 0.03, high: float = 0.15,
               fixed: float = 0.1) -> np.ndarray:
    """Decision intervals for one episode.

    dirichlet: irregular dts summing to t_total (official main.py, T_total = 5.0)
    uniform:   i.i.d. dts in [low, high]
    fixed:     every dt equals `fixed`
    """
    if mode == "dirichlet":
        return rng.dirichlet(np.ones(n_steps)) * t_total
    if mode == "uniform":
        return rng.uniform(low, high, n_steps)
    if mode == "fixed":
        return np.full(n_steps, fixed)
    if mode == "mixed":   # U2 training: half the episodes irregular, half wide uniform dts
        if rng.random() < 0.5:
            return rng.dirichlet(np.ones(n_steps)) * t_total
        return rng.uniform(0.02, 0.25, n_steps)
    raise ValueError(mode)


def spawn_on_path(env, rng: np.random.Generator, radius: float = 0.07, agent: int | None = None,
                  frac=(0.35, 0.65), jitter: float = 0.03, min_gap: float = 0.05) -> bool:
    """U4: add an obstacle on the straight line between an agent and its goal.
    Skips (returns False) if it would overlap any agent right away."""
    i = int(rng.integers(env.n)) if agent is None else agent
    p, g = env.pos[i], env.goals()[i]
    if np.linalg.norm(g - p) < 3 * radius:
        return False
    c = p + rng.uniform(*frac) * (g - p) + rng.normal(0, jitter, 2)
    gaps = np.linalg.norm(env.pos - c, axis=1) - env.radii - radius
    if gaps.min() < min_gap:
        return False
    env.add_obstacle(c, radius)
    return True


def make_spawner(rng: np.random.Generator, prob: float = 1.0, steps=(10, 25), radius: float = 0.07):
    """on_step callback: with probability `prob` per episode, spawn one obstacle on an
    agent's path at a random step in [steps[0], steps[1])."""
    plan = {}

    def on_step(t, env):
        if t == 0:
            plan["t"] = int(rng.integers(*steps)) if rng.random() < prob else -1
        if t == plan.get("t"):
            spawn_on_path(env, rng, radius)
    return on_step


@dataclass
class StepInfo:
    task_cost: np.ndarray        # (N,)  l_i = distance to goal
    penalty: np.ndarray          # (N,)  kappa_i = 10 * number of overlaps
    collided: np.ndarray         # (N,)  bool
    c_value: float               # global constraint c(x); > 0 means unsafe
    cont_penalty: np.ndarray     # (N,)  continuous proximity cost (logging only)
    dt: float
    c_agent: np.ndarray = None   # (N,)  per-agent constraint signal (> 0 unsafe)
    extras: dict = field(default_factory=dict)


class CTMPE:
    """Vectorized (over agents) continuous-time MPE.

    Observation of agent i (obs_mode="official", same order as the official code):
        [vel(2), pos(2), goal_i - pos(2), (obstacle_k - pos)(2*M), (agent_j - pos)(2*(N-1))]
    obs_mode="knn" gives a fixed-size observation that stays valid when obstacles are
    added or the number of agents changes (our U4):
        [vel, pos, goal - pos, k nearest obstacles (rel_x, rel_y, radius, mask) * k_obs,
         k nearest agents (rel_x, rel_y, mask) * k_agents]
    """

    def __init__(self, scenario: Scenario | str, *, sensitivity: float = 2.0,
                 damping: float = 2.5, damping_mode: str = "per_time",
                 noise_std: float = 0.0, obs_mode: str = "official",
                 k_obs: int = 3, k_agents: int = 2, collision_penalty: float = 10.0,
                 state_slots: int | None = None, seed: int | None = None):
        self.state_slots = state_slots
        self.sc = make_scenario(scenario) if isinstance(scenario, str) else scenario
        self.sensitivity = sensitivity
        # Official: v *= (1 - 0.25) per step at mean dt 0.1  ->  rate 2.5 per second.
        self.damping = damping
        self.damping_mode = damping_mode
        self.noise_std = noise_std
        self.obs_mode = obs_mode
        self.k_obs, self.k_agents = k_obs, k_agents
        self.collision_penalty = collision_penalty
        self.rng = np.random.default_rng(seed)
        self.n = self.sc.n_agents
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self, seed: int | None = None) -> np.ndarray:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.pos = self.sc.agent_starts.copy()
        if self.sc.start_jitter > 0:
            self.pos += self.rng.uniform(-self.sc.start_jitter, self.sc.start_jitter, self.pos.shape)
            self.pos = np.clip(self.pos, -ARENA, ARENA)
        self.vel = np.zeros_like(self.pos)
        self.obstacles = self.sc.obstacles.copy()
        self.obstacle_radii = self.sc.obstacle_radii.copy()
        self.radii = np.full(self.n, self.sc.agent_radius)
        self.t = 0.0
        return self.observations()

    def add_obstacle(self, pos, radius: float) -> None:
        """Spawn a new static obstacle mid-episode (U4)."""
        self.obstacles = np.vstack([self.obstacles, np.asarray(pos, float)[None]])
        self.obstacle_radii = np.append(self.obstacle_radii, float(radius))

    def goals(self) -> np.ndarray:
        """Current goal of each agent, shape (N, 2)."""
        if not self.sc.nearest_goal:
            return self.sc.goals[: self.n]
        d = np.linalg.norm(self.pos[:, None] - self.sc.goals[None], axis=-1)
        return self.sc.goals[d.argmin(axis=1)]

    def state(self) -> np.ndarray:
        """Global state x for the centralized critic: [pos (2N), vel (2N), obstacles (2M)].
        With state_slots=K (U4) the obstacle part has a fixed size: K slots of
        (x, y, radius), nearest-to-centroid first, padded with far-away zero-size slots."""
        if self.state_slots is None:
            return np.concatenate([self.pos.ravel(), self.vel.ravel(), self.obstacles.ravel()])
        K = self.state_slots
        slots = np.tile(np.array([3.0, 3.0, 0.0]), (K, 1))
        if len(self.obstacles):
            order = np.argsort(np.linalg.norm(self.obstacles - self.pos.mean(0), axis=1))[:K]
            slots[: len(order), :2] = self.obstacles[order]
            slots[: len(order), 2] = self.obstacle_radii[order]
        return np.concatenate([self.pos.ravel(), self.vel.ravel(), slots.ravel()])

    def get_snapshot(self) -> dict:
        return {k: getattr(self, k).copy() for k in ("pos", "vel", "obstacles", "obstacle_radii")} | {"t": self.t}

    def set_snapshot(self, snap: dict) -> None:
        for k in ("pos", "vel", "obstacles", "obstacle_radii"):
            setattr(self, k, snap[k].copy())
        self.t = snap["t"]

    # ----------------------------------------------------------- safety terms
    def pair_gaps(self):
        """Signed gaps d - (r_a + r_b) for agent-obstacle (N, M) and agent-agent (N, N) pairs.
        Negative gap = overlap = collision."""
        d_ao = np.linalg.norm(self.pos[:, None] - self.obstacles[None], axis=-1)
        gap_ao = d_ao - (self.radii[:, None] + self.obstacle_radii[None])
        d_aa = np.linalg.norm(self.pos[:, None] - self.pos[None], axis=-1)
        gap_aa = d_aa - (self.radii[:, None] + self.radii[None])
        np.fill_diagonal(gap_aa, np.inf)
        if not self.sc.agent_agent_constraint:
            gap_aa[:] = np.inf
        return gap_ao, gap_aa

    def agent_constraints(self) -> np.ndarray:
        """Per-agent constraint signal c_i (> 0 means agent i overlaps something).

        delta_i = max over agent i's pairs of (r_a + r_b - distance), shaped like the
        paper's continuous proximity cost: phi(delta) = 20*delta if delta > 0 else 0.5*delta.
        Continuous and monotone in the worst gap, so a critic can learn its future max.
        """
        gap_ao, gap_aa = self.pair_gaps()
        worst = np.minimum(gap_ao.min(axis=1, initial=np.inf), gap_aa.min(axis=1, initial=np.inf))
        delta = np.where(np.isfinite(worst), -worst, -1.0)
        return np.where(delta > 0, 20.0 * delta, 0.5 * delta)

    def constraint_value(self) -> float:
        """c(x) = max over pairs of (r_a + r_b - distance). c(x) <= 0 is safe."""
        gap_ao, gap_aa = self.pair_gaps()
        worst = min(gap_ao.min(initial=np.inf), gap_aa.min(initial=np.inf))
        return float(-worst) if np.isfinite(worst) else -np.inf

    # ------------------------------------------------------------------- step
    def step(self, actions: np.ndarray, dt: float):
        u = np.clip(np.asarray(actions, dtype=np.float64).reshape(self.n, 2), -1.0, 1.0)
        force = self.sensitivity * u
        if self.damping_mode == "per_time":
            self.vel = self.vel + (force - self.damping * self.vel) * dt
        elif self.damping_mode == "per_step":   # official code: dt-dependent physics
            self.vel = self.vel * (1.0 - 0.25) + force * dt
        else:
            raise ValueError(self.damping_mode)
        self.pos = self.pos + self.vel * dt
        if self.noise_std > 0:
            # Brownian-style process noise (App. D.2): std scales with sqrt(dt)
            s = self.noise_std * np.sqrt(dt)
            self.pos = self.pos + self.rng.normal(0, s, self.pos.shape)
            self.vel = self.vel + self.rng.normal(0, s, self.vel.shape)
        self.pos = np.clip(self.pos, -ARENA, ARENA)
        self.t += dt

        gap_ao, gap_aa = self.pair_gaps()
        hits = (gap_ao < 0).sum(axis=1) + (gap_aa < 0).sum(axis=1)
        task_cost = np.linalg.norm(self.pos - self.goals(), axis=1)
        # paper App. C.1: phi(delta) = 20*delta if overlapping else 0.5*delta, delta = r_a + r_o - d
        delta = -gap_ao
        pen = 0.5 * np.where(delta > 0, 20.0 * delta, 0.5 * delta).sum(axis=1)
        info = StepInfo(
            task_cost=task_cost,
            penalty=self.collision_penalty * hits,
            collided=hits > 0,
            c_value=self.constraint_value(),
            cont_penalty=pen,
            dt=float(dt),
            c_agent=self.agent_constraints(),
        )
        return self.observations(), info

    # ------------------------------------------------------------ observation
    def observations(self) -> np.ndarray:
        g = self.goals()
        base = [self.vel, self.pos, g - self.pos]
        if self.obs_mode == "official":
            # only the scenario's original obstacles: a fixed-size policy cannot see spawned ones
            m0 = len(self.sc.obstacles)
            rel_o = (self.obstacles[None, :m0] - self.pos[:, None]).reshape(self.n, -1)
            rel_a = np.stack([np.delete(self.pos, i, 0) - self.pos[i] for i in range(self.n)]).reshape(self.n, -1)
            return np.concatenate(base + [rel_o, rel_a], axis=1).astype(np.float32)
        if self.obs_mode == "knn":
            return np.concatenate(base + [self._knn_obstacles(), self._knn_agents()], axis=1).astype(np.float32)
        raise ValueError(self.obs_mode)

    def _knn_obstacles(self) -> np.ndarray:
        out = np.zeros((self.n, self.k_obs, 4))
        if len(self.obstacles):
            rel = self.obstacles[None] - self.pos[:, None]                     # (N, M, 2)
            gap = np.linalg.norm(rel, axis=-1) - self.obstacle_radii[None]
            order = np.argsort(gap, axis=1)[:, : self.k_obs]
            for i in range(self.n):
                for slot, k in enumerate(order[i]):
                    out[i, slot] = [*rel[i, k], self.obstacle_radii[k], 1.0]
        return out.reshape(self.n, -1)

    def _knn_agents(self) -> np.ndarray:
        out = np.zeros((self.n, self.k_agents, 3))
        rel = self.pos[None] - self.pos[:, None]                               # (N, N, 2)
        d = np.linalg.norm(rel, axis=-1)
        np.fill_diagonal(d, np.inf)
        order = np.argsort(d, axis=1)[:, : self.k_agents]
        for i in range(self.n):
            for slot, j in enumerate(order[i]):
                if np.isfinite(d[i, j]):
                    out[i, slot] = [*rel[i, j], 1.0]
        return out.reshape(self.n, -1)

    @property
    def obs_dim(self) -> int:
        return self.observations().shape[1]

    @property
    def state_dim(self) -> int:
        return self.state().shape[0]
