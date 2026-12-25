"""P2 tests: EPI math (Eq. 8-12) and the agent's update loop."""

import math

import numpy as np
import pytest
import torch

from epiplus.algo.epi import (EPIAgent, EPIConfig, discounted_returns, epigraph_value,
                              return_branch_mask, suffix_max, z_star)
from epiplus.envs.ct_mpe import CTMPE
from epiplus.eval.runner import evaluate, rollout


# ---------------------------------------------------------- pure helpers
def test_discounted_returns_matches_hand_computation():
    l = torch.tensor([[1.0], [2.0], [3.0]])
    dt = torch.tensor([0.1, 0.2, 0.3])
    g = 0.9
    G2 = 3 * 0.3
    G1 = 2 * 0.2 + g ** 0.2 * G2
    G0 = 1 * 0.1 + g ** 0.1 * G1
    np.testing.assert_allclose(discounted_returns(l, dt, g)[:, 0].numpy(), [G0, G1, G2], rtol=1e-6)


def test_suffix_max():
    c = torch.tensor([[1.0], [-2.0], [3.0], [0.0]])
    assert suffix_max(c)[:, 0].tolist() == [3.0, 3.0, 3.0, 0.0]


def test_epigraph_value_and_branch_mask():
    vc = torch.tensor([[-1.0], [0.5], [-0.1]])
    vr = torch.tensor([[2.0], [2.0], [0.0]])
    z = torch.tensor([[1.0], [1.0], [0.5]])
    np.testing.assert_allclose(epigraph_value(vc, vr, z)[:, 0].numpy(), [1.0, 1.0, -0.1])
    assert return_branch_mask(vc, vr, z)[:, 0].tolist() == [1.0, 1.0, 0.0]


def test_z_star_is_smallest_feasible_z():
    """Eq. 8: max(V_cons, V_ret - z*) <= 0 holds, and any smaller z violates it."""
    rng = torch.Generator().manual_seed(0)
    vr = torch.rand(200, 1, generator=rng) * 8
    vc = -torch.rand(200, 1, generator=rng)          # feasible states
    z = z_star(vc, vr, 0.0, 10.0)
    assert torch.all(epigraph_value(vc, vr, z) <= 1e-6)
    assert torch.all(epigraph_value(vc, vr, z - 1e-3) > 0)


def test_z_star_infeasible_goes_to_z_max_and_is_clipped():
    vc = torch.tensor([[0.3], [-0.1], [-0.1]])
    vr = torch.tensor([[1.0], [50.0], [-5.0]])
    assert z_star(vc, vr, 0.0, 10.0)[:, 0].tolist() == [10.0, 10.0, 0.0]


# -------------------------------------------------------------- VGI check
def test_vgi_target_is_exact_for_linear_system_and_quadratic_value():
    """For x' = A x and V(x) = x^T P x with stage l = x^T Q x, the recursion
    grad V(x) = grad l dt + gamma^dt (dx'/dx)^T grad V(x') holds when P solves the
    discrete Lyapunov equation P = Q dt + gamma^dt A^T P A. The transition Jacobian
    (not the rate Jacobian, as in the official code) is what makes it exact."""
    from scipy.linalg import solve_discrete_lyapunov
    dt, gamma = 0.1, 0.99
    Ac = np.array([[0.0, 1.0], [-1.0, -0.5]])
    A = np.eye(2) + dt * Ac
    Q = np.eye(2)
    g = gamma ** dt
    P = solve_discrete_lyapunov(math.sqrt(g) * A.T, Q * dt)
    x = np.array([0.7, -0.3])
    x2 = A @ x
    lhs = 2 * P @ x
    rhs_transition = 2 * Q @ x * dt + g * A.T @ (2 * P @ x2)
    np.testing.assert_allclose(lhs, rhs_transition, rtol=1e-8)
    rhs_rate = 2 * Q @ x * dt + g * Ac.T @ (2 * P @ x2)     # official-code variant
    assert np.abs(lhs - rhs_rate).max() > 0.1


# ------------------------------------------------------------- agent loop
def _episode(seed=0, n_steps=20):
    env = CTMPE("formation", seed=seed)
    ag = EPIAgent(env.n, env.obs_dim, 2, EPIConfig(seed=seed), state_dim=env.state_dim)
    tr = rollout(env, lambda o, dt, e: ag.act(o, dt, e), n_steps, rng=np.random.default_rng(seed))
    return env, ag, tr


def test_rollout_shapes():
    env, _, tr = _episode()
    assert tr["obs"].shape == (20, 3, env.obs_dim)
    assert tr["act"].shape == (20, 3, 2)
    assert tr["l"].shape == tr["c"].shape == tr["kappa"].shape == (20, 3)
    assert abs(tr["dt"].sum() - 5.0) < 1e-4       # dirichlet dts sum to T = 5 s


@pytest.mark.parametrize("cfg", [
    {}, {"epigraph": False}, {"use_vgi": False}, {"use_residual": False},
    {"use_target": False}, {"vgi_jacobian": "official"}, {"critic_input": "obs"}, {"time_input": False}, {"bootstrap": True},
])
def test_update_runs_and_losses_are_finite(cfg):
    env = CTMPE("formation", seed=0)
    ag = EPIAgent(env.n, env.obs_dim, 2, EPIConfig(seed=0, **cfg), state_dim=env.state_dim)
    tr = rollout(env, lambda o, dt, e: ag.act(o, dt, e), 20, rng=np.random.default_rng(0))
    logs = ag.update(tr)
    assert all(np.isfinite(v) for v in logs.values())


def test_update_changes_actor_and_critics():
    env, ag, tr = _episode()
    before = [p.clone() for p in ag.actors[0].parameters()] + [p.clone() for p in ag.v_ret[0].parameters()]
    ag.update(tr)
    after = list(ag.actors[0].parameters()) + list(ag.v_ret[0].parameters())
    assert any(not torch.equal(a, b) for a, b in zip(before, after))


def test_deterministic_act_and_save_load_roundtrip():
    env, ag, _ = _episode()
    obs = env.observations()
    a1 = ag.act(obs, 0.1, explore=False)
    ag2 = EPIAgent.from_state_dict(ag.state_dict())
    np.testing.assert_allclose(ag2.act(obs, 0.1, explore=False), a1)
    assert np.all(np.abs(a1) <= 1)


def test_dynamics_model_learns_on_repeated_data():
    env, ag, tr = _episode()
    first = ag.update(tr)["dyn"]
    for _ in range(30):
        last = ag.update(tr)["dyn"]
    assert last < first


def test_evaluate_reports_metrics():
    env, ag, _ = _episode()
    res = evaluate(lambda s: CTMPE("formation", seed=s), lambda o, dt, e: ag.act(o, dt, e), n_episodes=3, n_steps=10)
    assert 0.0 <= res["violation_rate"] <= 1.0 and res["episodes"] == 3


def test_merged_steps_match_separate_steps():
    """_multi_step on networks with disjoint parameters == one _step per network
    (per-network clipping, per-parameter Adam), which is what the speedup relies on."""
    from torch import nn as tnn
    torch.manual_seed(0)
    make = lambda: [tnn.Linear(4, 1) for _ in range(3)]
    a, b = make(), make()
    for na, nb in zip(a, b):
        nb.load_state_dict(na.state_dict())
    oa = [torch.optim.Adam(n.parameters(), lr=0.1) for n in a]
    ob = [torch.optim.Adam(n.parameters(), lr=0.1) for n in b]
    ag = EPIAgent.__new__(EPIAgent)
    ag.cfg = EPIConfig(grad_clip=0.05)                 # small clip so clipping is active
    x = torch.randn(16, 4)
    for _ in range(5):
        for n, o in zip(a, oa):
            ag._step(o, (n(x) ** 2).mean() * 10, n.parameters())
        ag._multi_step(ob, sum((n(x) ** 2).mean() * 10 for n in b), [list(n.parameters()) for n in b])
    for na, nb in zip(a, b):
        for pa, pb in zip(na.parameters(), nb.parameters()):
            assert torch.allclose(pa, pb, atol=1e-6)
