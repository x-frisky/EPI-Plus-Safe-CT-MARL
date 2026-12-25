"""Tests for the EPI+ upgrades: U1 ensemble, U2 discrete residual, U3 CBF shield,
U4 dynamic scenes (spawns, fixed-size observations and state)."""

import numpy as np
import pytest
import torch

from epiplus.algo.epi import EPIAgent, EPIConfig
from epiplus.envs.ct_mpe import CTMPE, make_spawner, sample_dts, spawn_on_path
from epiplus.eval.runner import evaluate, rollout
from epiplus.models.networks import EnsembleDynamics
from epiplus.safety.cbf_shield import CBFShield


def _agent(env, **cfg):
    return EPIAgent(env.n, env.obs_dim, 2, EPIConfig(seed=0, **cfg), state_dim=env.state_dim)


# ---------------------------------------------------------------- U3 shield
def test_shield_leaves_safe_actions_unchanged():
    env = CTMPE("target")
    env.pos[:] = [[-0.8, -0.8], [0.8, -0.8]]          # far from everything
    a = np.array([[0.3, -0.2], [0.1, 0.4]])
    np.testing.assert_allclose(CBFShield()(env, a), a)


def test_shield_output_satisfies_hocbf_constraints():
    rng = np.random.default_rng(0)
    sh = CBFShield(passes=50)
    for _ in range(200):
        env = CTMPE("formation")
        env.pos = rng.uniform(-0.8, 0.8, env.pos.shape)
        env.vel = rng.uniform(-0.5, 0.5, env.vel.shape)
        if env.constraint_value() > -0.02:
            continue
        a = rng.uniform(-1, 1, (env.n, 2))
        out = sh(env, a)
        assert np.all(np.abs(out) <= 1 + 1e-9)
        for i in range(env.n):
            for c_a, c_b in sh.constraints(env, i):
                # satisfied unless the actuator box makes it infeasible
                if np.linalg.norm(c_a, 1) * 1.0 > abs(c_b):
                    assert c_a @ out[i] >= c_b - 1e-3


def test_shield_stops_head_on_collision():
    """Agent driven straight at an obstacle: unshielded it hits, shielded it does not."""
    def run(shield):
        env = CTMPE("target")
        env.pos[0] = [0.5, 0.2]; env.pos[1] = [-0.9, -0.9]
        hits = 0
        for _ in range(60):
            a = np.array([[0.0, 1.0], [0.0, 0.0]])     # full throttle at the obstacle (0.5, 0.5)
            if shield:
                a = CBFShield()(env, a)
            _, info = env.step(a, 0.05)
            hits += int(info.collided[0])
        return hits
    assert run(False) > 0
    assert run(True) == 0


def test_shield_reduces_collisions_of_random_policy():
    pol = lambda o, dt, e: np.random.default_rng(int(dt * 1e6)).uniform(-1, 1, (3, 2))
    mk = lambda s: CTMPE("formation", seed=s)
    base = evaluate(mk, pol, 20, 50, "uniform")
    safe = evaluate(mk, pol, 20, 50, "uniform", action_filter=CBFShield())
    assert safe["collisions"] < 0.5 * max(base["collisions"], 1e-9) or base["collisions"] == 0


# --------------------------------------------------------------- U4 scenes
def test_spawn_on_path_places_obstacle_between_agent_and_goal():
    env = CTMPE("formation")
    rng = np.random.default_rng(0)
    n0 = len(env.obstacles)
    assert spawn_on_path(env, rng, agent=1, jitter=0.0)
    c = env.obstacles[-1]
    p, g = env.pos[1], env.goals()[1]
    t = (c - p) @ (g - p) / ((g - p) @ (g - p))
    assert 0.3 < t < 0.7 and len(env.obstacles) == n0 + 1


def test_state_slots_and_knn_obs_keep_fixed_size_under_spawns():
    env = CTMPE("formation", obs_mode="knn", state_slots=4)
    d_s, d_o = env.state_dim, env.obs_dim
    env.add_obstacle([0.3, 0.3], 0.07)
    env.add_obstacle([-0.3, 0.3], 0.07)
    assert env.state_dim == d_s and env.obs_dim == d_o


def test_official_obs_ignores_spawned_obstacles():
    env = CTMPE("formation")
    o0 = env.observations().copy()
    env.add_obstacle([0.3, 0.3], 0.07)
    np.testing.assert_array_equal(env.observations(), o0)   # base policy is blind to it


def test_spawner_spawns_once_per_episode():
    env = CTMPE("formation", obs_mode="knn", state_slots=4)
    sp = make_spawner(np.random.default_rng(0), prob=1.0, steps=(5, 6))
    rollout(env, lambda o, dt, e: np.zeros((3, 2)), 20, on_step=sp)
    assert len(env.obstacles) == 3


def test_mixed_dt_mode():
    rng = np.random.default_rng(0)
    for _ in range(20):
        d = sample_dts(rng, 50, "mixed")
        assert d.shape == (50,) and np.all(d > 0)


# ------------------------------------------------------------ U1 / U2 agent
def test_ensemble_mean_and_members():
    ens = EnsembleDynamics(6, 4, k=5)
    x, u, dt = torch.randn(8, 6), torch.randn(8, 4), torch.full((8, 1), 0.1)
    rm = ens.rate_members(x, u, dt)
    assert rm.shape == (5, 8, 6)
    torch.testing.assert_close(ens.rate(x, u, dt), rm.mean(0))
    torch.testing.assert_close(ens(x, u, dt), x + dt * rm.mean(0))


@pytest.mark.parametrize("cfg", [
    {"ensemble_k": 5, "unc_kappa": 1.0},
    {"residual_mode": "discrete"},
    {"ensemble_k": 3, "unc_kappa": 0.5, "residual_mode": "discrete"},
])
def test_epiplus_updates_are_finite(cfg):
    env = CTMPE("formation", seed=0)
    ag = _agent(env, **cfg)
    tr = rollout(env, lambda o, dt, e: ag.act(o, dt, e), 20, "mixed", np.random.default_rng(0))
    logs = ag.update(tr)
    assert all(np.isfinite(v) for v in logs.values())


def test_epiplus_with_spawns_and_slots_trains():
    env = CTMPE("formation", obs_mode="knn", state_slots=4, seed=0)
    ag = _agent(env, ensemble_k=3, unc_kappa=1.0, residual_mode="discrete")
    rng = np.random.default_rng(0)
    sp = make_spawner(rng, prob=1.0, steps=(3, 8))
    for _ in range(2):
        env.reset(seed=1)
        tr = rollout(env, lambda o, dt, e: ag.act(o, dt, e), 15, "mixed", rng, on_step=sp)
        assert tr["state"].shape == (15, env.state_dim)
        logs = ag.update(tr)
    assert all(np.isfinite(v) for v in logs.values())


def test_discrete_residual_is_exact_for_the_training_target_at_any_dt():
    """The return target is G(tau) = l dt + g^dt G(tau - dt) (discounted_returns). The U2
    residual (g^dt V(tau - dt) - V(tau)) / dt + l is exactly 0 on it for every dt, while the
    first-order form dV/dt + l + ln(g) V (paper Eq. 10) has an O(dt) error that grows with dt."""
    g, l = 0.99, 0.7
    errs_first_order = []
    for dt in (0.01, 0.1, 0.3):
        n = int(round(6.0 / dt))
        G = np.zeros(n + 1)
        for k in range(1, n + 1):
            G[k] = l * dt + g ** dt * G[k - 1]            # G[k] = value with k steps left
        disc = (g ** dt * G[:-1] - G[1:]) / dt + l
        assert np.abs(disc).max() < 1e-9
        dVdt = -(G[1:] - G[:-1]) / dt                     # value falls as time runs out
        errs_first_order.append(np.abs(dVdt + l + np.log(g) * G[1:]).max())
    assert errs_first_order[0] < errs_first_order[1] < errs_first_order[2]
