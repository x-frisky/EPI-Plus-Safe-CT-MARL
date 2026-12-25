"""Tests for the MAPPO-Lagrangian baseline."""

import numpy as np
import torch

from epiplus.algo.mappo_lag import MAPPOLagAgent, MAPPOLagConfig, gae
from epiplus.envs.ct_mpe import CTMPE
from epiplus.eval.runner import rollout


def test_gae_with_lambda_one_equals_discounted_return_minus_value():
    costs = torch.tensor([1.0, 2.0, 3.0])
    dts = torch.tensor([0.1, 0.2, 0.3])
    values = torch.tensor([0.5, 0.4, 0.3])
    g = 0.9
    adv, ret = gae(costs, values, dts, g, lam=1.0)
    G2 = 3 * 0.3
    G1 = 2 * 0.2 + g ** 0.2 * G2
    G0 = 1 * 0.1 + g ** 0.1 * G1
    np.testing.assert_allclose(ret.numpy(), [G0, G1, G2], rtol=1e-5)
    np.testing.assert_allclose(adv.numpy(), np.array([G0, G1, G2]) - values.numpy(), rtol=1e-5)


def test_lagrange_multiplier_rises_with_collisions_and_stays_nonnegative():
    ag = MAPPOLagAgent(3, 14, 2, MAPPOLagConfig(seed=0, cost_budget=1.0, lambda_lr=0.05, epochs=1))
    env = CTMPE("formation", seed=0)
    tr = rollout(env, lambda o, dt, e: ag.act(o, dt, e), 10, rng=np.random.default_rng(0))
    tr["kappa"][:] = 0.0
    tr["kappa"][0, 0] = 10.0    # one collision -> J_k = 5 > budget 1
    logs = ag.update(tr)
    assert np.isclose(logs["lambda"], 0.05 * (5.0 - 1.0))
    assert np.isfinite(logs["actor"]) and np.isfinite(logs["critic"])
    tr["kappa"][:] = 0.0        # safe episodes: J_k = 0 < budget -> lambda shrinks to 0
    for _ in range(5):
        ag.update(tr)
    assert ag.lam == 0.0
