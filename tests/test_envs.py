"""P1 environment tests: continuous-time MPE and the coupled oscillator."""

import numpy as np
import pytest
from scipy.linalg import solve_continuous_are

from epiplus.envs import (CTMPE, SCENARIOS, CoupledOscillator, LQRGroundTruth,
                          make_scenario, rollout_ground_truth, sample_dts)
from epiplus.envs.oscillator import barrier, stage_cost, system_matrices


# ----------------------------------------------------------------- CT-MPE
@pytest.mark.parametrize("name", SCENARIOS)
def test_scenarios_start_safe_and_shapes_match(name):
    env = CTMPE(name, seed=0)
    obs = env.reset()
    assert obs.shape == (env.n, env.obs_dim)
    assert env.constraint_value() <= 0, "agents must not start inside an obstacle"
    obs2, info = env.step(np.zeros((env.n, 2)), 0.1)
    assert obs2.shape == obs.shape
    assert info.task_cost.shape == (env.n,)


def test_official_observation_layout():
    env = CTMPE("formation")
    o = env.observations()[0]
    # vel(2) pos(2) rel_goal(2) rel_obs(2*2) rel_agents(2*2) = 14
    assert o.shape == (14,)
    np.testing.assert_allclose(o[2:4], env.pos[0])
    np.testing.assert_allclose(o[4:6], env.goals()[0] - env.pos[0], atol=1e-6)
    np.testing.assert_allclose(o[6:8], env.obstacles[0] - env.pos[0], atol=1e-6)


def test_zero_action_from_rest_stays_still():
    env = CTMPE("target")
    p0 = env.pos.copy()
    for _ in range(10):
        env.step(np.zeros((env.n, 2)), 0.1)
    np.testing.assert_allclose(env.pos, p0)


def test_dt_consistency_per_time_damping():
    """Two half-steps should be close to one full step (consistent continuous-time physics)."""
    a = np.array([[1.0, 0.5], [-0.3, 0.8]])
    e1, e2 = CTMPE("target"), CTMPE("target")
    e1.vel[:] = 0.3
    e2.vel[:] = 0.3
    e1.step(a, 0.02)
    e2.step(a, 0.01); e2.step(a, 0.01)
    assert np.abs(e1.pos - e2.pos).max() < 2e-4


def test_official_per_step_damping_is_dt_dependent():
    """The official code damps velocity once per step, so smaller steps damp more per second."""
    def speed_after(mode, dt, t=1.0):
        e = CTMPE("target", damping_mode=mode)
        e.vel[:] = 1.0
        for _ in range(int(round(t / dt))):
            e.step(np.zeros((e.n, 2)), dt)
        return np.abs(e.vel).max()
    # per_time: same physical time -> similar speed for different dt
    assert abs(speed_after("per_time", 0.05) - speed_after("per_time", 0.1)) < 0.03
    # per_step: very different
    assert speed_after("per_step", 0.1) > 5 * speed_after("per_step", 0.05)


def test_collision_flag_fires_exactly_on_overlap():
    env = CTMPE("target")
    r = env.radii[0] + env.obstacle_radii[0]
    env.pos[0] = env.obstacles[0] + np.array([r + 1e-3, 0.0])
    env.pos[1] = np.array([-0.9, -0.9])
    _, info = env.step(np.zeros((env.n, 2)), 1e-9)
    assert not info.collided[0] and info.c_value < 0
    env.pos[0] = env.obstacles[0] + np.array([r - 1e-3, 0.0])
    _, info = env.step(np.zeros((env.n, 2)), 1e-9)
    assert info.collided[0] and info.penalty[0] == 10.0 and info.c_value > 0


def test_agent_agent_collision_counts():
    env = CTMPE("formation")
    env.pos[1] = env.pos[0] + np.array([0.05, 0.0])   # radii 0.05 + 0.05 > 0.05
    _, info = env.step(np.zeros((env.n, 2)), 1e-9)
    assert info.collided[0] and info.collided[1] and not info.collided[2]


def test_noise_free_is_deterministic_and_seeded_noise_reproducible():
    acts = np.random.default_rng(1).uniform(-1, 1, (20, 3, 2))
    def run(noise, seed):
        e = CTMPE("formation", noise_std=noise, seed=seed)
        for a in acts:
            e.step(a, 0.1)
        return e.pos.copy()
    np.testing.assert_array_equal(run(0.0, 1), run(0.0, 2))
    np.testing.assert_array_equal(run(0.5, 7), run(0.5, 7))
    assert not np.allclose(run(0.5, 7), run(0.5, 8))


def test_positions_are_clipped_to_arena():
    env = CTMPE("target")
    for _ in range(200):
        env.step(np.ones((env.n, 2)), 0.1)
    assert np.all(np.abs(env.pos) <= 1.0)


def test_add_obstacle_mid_episode_and_knn_obs_shape_is_fixed():
    env = CTMPE("formation", obs_mode="knn", k_obs=3, k_agents=2)
    d0 = env.obs_dim
    env.add_obstacle([0.3, 0.3], 0.1)
    env.add_obstacle([-0.3, 0.3], 0.1)
    assert len(env.obstacles) == 4
    assert env.obs_dim == d0
    _, info = env.step(np.zeros((env.n, 2)), 0.1)
    assert np.isfinite(info.c_value)


def test_coop_nav_uses_nearest_goal():
    env = CTMPE("coop_nav", seed=0)
    env.pos[0] = env.sc.goals[2] + 0.01
    assert np.allclose(env.goals()[0], env.sc.goals[2])


def test_sample_dts_modes():
    rng = np.random.default_rng(0)
    d = sample_dts(rng, 50, "dirichlet", t_total=5.0)
    assert d.shape == (50,) and np.all(d > 0) and abs(d.sum() - 5.0) < 1e-9
    u = sample_dts(rng, 50, "uniform", low=0.03, high=0.15)
    assert u.min() >= 0.03 and u.max() <= 0.15
    assert np.all(sample_dts(rng, 5, "fixed", fixed=0.07) == 0.07)


# ------------------------------------------------------------- Oscillator
def test_lqr_matches_scipy_and_solves_riccati():
    A, B, Q, R = system_matrices()
    gt = LQRGroundTruth()
    np.testing.assert_allclose(gt.P, solve_continuous_are(A, B, Q, R))
    residual = A.T @ gt.P + gt.P @ A - gt.P @ B @ np.linalg.inv(R) @ B.T @ gt.P + Q
    assert np.abs(residual).max() < 1e-8
    # closed loop is stable
    assert np.all(np.linalg.eigvals(A - B @ gt.K).real < 0)


def test_stage_cost_equals_quadratic_form():
    _, _, Q, R = system_matrices()
    rng = np.random.default_rng(0)
    for _ in range(10):
        x, u = rng.normal(size=4), rng.normal(size=2)
        assert np.isclose(stage_cost(x, u), x @ Q @ x + u @ R @ u)


def test_paper_first_order_cbf_is_degenerate():
    """FINDING: h depends only on positions, so grad_h^T B = 0 for every state.
    The paper's first-order projection can never change u (official code falls back to LQR)."""
    gt = LQRGroundTruth(alpha=5.0, mode="first_order")
    rng = np.random.default_rng(0)
    for _ in range(50):
        x, u_nom = rng.normal(size=4), rng.normal(size=2) * 5
        a, _ = gt.constraint_coeffs(x)
        np.testing.assert_array_equal(a, 0.0)
        np.testing.assert_allclose(gt.cbf_project(x, u_nom), u_nom)


def test_hocbf_projection_satisfies_constraint_and_is_minimal():
    gt = LQRGroundTruth(alpha=5.0, mode="hocbf")
    rng = np.random.default_rng(0)
    for _ in range(200):
        x = rng.normal(size=4)
        u_nom = rng.normal(size=2) * 5
        a, b = gt.constraint_coeffs(x)
        assert np.linalg.norm(a) > 0
        u = gt.cbf_project(x, u_nom)
        assert a @ u >= b - 1e-9
        if a @ u_nom >= b:
            np.testing.assert_allclose(u, u_nom)   # untouched when already safe
        else:
            assert np.isclose(a @ u, b)           # projection lands on the boundary
            # minimal in the W-metric: any other feasible point on the boundary costs more
            v = u + rng.normal(size=2) * 0.1
            v = v + (b - a @ v) / (a @ a) * a
            d = lambda w: (w - u_nom) @ gt.W @ (w - u_nom)
            assert d(u) <= d(v) + 1e-9


def _safe_starts(gt, n, seed=0):
    rng, out = np.random.default_rng(seed), []
    while len(out) < n:
        x2 = rng.uniform(-1, 1)
        x0 = np.array([x2 - rng.uniform(0, 0.5), rng.uniform(-2, 2), x2, rng.uniform(-2, 2)])
        if gt.psi1(x0) >= 0:          # inside the HOCBF safe set
            out.append(x0)
    return out


def test_hocbf_ground_truth_is_safe_where_paper_version_is_not():
    gt = LQRGroundTruth(alpha=5.0, mode="hocbf")
    viol = {"first_order": 0, "hocbf": 0}
    for x0 in _safe_starts(gt, 200):
        for mode in viol:
            xs, _, _ = rollout_ground_truth(x0, dt=0.05, mode=mode)
            viol[mode] += int((xs[:, 0] - xs[:, 2] - 0.02).max() > 1e-6)
    assert viol["hocbf"] == 0
    assert viol["first_order"] > 0


def test_ground_truth_rollout_stays_safe_and_values_decrease():
    xs, us, values = rollout_ground_truth(x0=(1.0, 0.0, 1.0, 0.0), dt=0.05)
    assert xs.shape == (31, 4) and us.shape == (30, 2)
    assert np.all(xs[:, 0] <= xs[:, 2] + 0.02 + 1e-9), "ground truth must respect x1 <= x2 + 0.02"
    assert np.all(np.abs(us) <= 10.0 + 1e-9)
    assert values[0] > values[-2] > 0 and values[-1] == 0


def test_oscillator_env_step_and_violation():
    env = CoupledOscillator(x0=(0.5, 0.0, 0.0, 0.0))     # starts violating x1 <= x2 + 0.02
    x, info, done = env.step(np.zeros(2), 0.05)
    assert info["violated"] and info["penalty"] == -10.0 and info["c_value"] > 0
    assert np.isclose(info["reward"], -info["cost"] / 30.0)
    assert not done
    for _ in range(29):
        x, info, done = env.step(np.zeros(2), 0.05)
    assert done
