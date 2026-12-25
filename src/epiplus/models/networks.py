"""Neural networks of EPI (paper Table 2; activations follow the official code)."""

from __future__ import annotations

import torch
from torch import nn


class AdaptiveTanh(nn.Module):
    """tanh(a * x) with a learnable per-unit slope a (official network.py)."""

    def __init__(self, features: int, init_a: float = 1.0):
        super().__init__()
        self.a = nn.Parameter(torch.full((features,), init_a))

    def forward(self, x):
        return torch.tanh(x * self.a)


def _mlp(inp: int, out: int, hidden=(128, 128), act: str = "tanh") -> nn.Sequential:
    layers, d = [], inp
    for h in hidden:
        layers.append(nn.Linear(d, h))
        layers.append(nn.Tanh() if act == "tanh" else nn.ReLU() if act == "relu" else AdaptiveTanh(h))
        d = h
    layers.append(nn.Linear(d, out))
    return nn.Sequential(*layers)


class ValueNet(nn.Module):
    """Scalar critic V(x): FC128-FC128-1, tanh (V_ret and V_cons)."""

    def __init__(self, state_dim: int, act: str = "tanh"):
        super().__init__()
        self.net = _mlp(state_dim, 1, act=act)

    def forward(self, x):
        return self.net(x)


class DynamicsNet(nn.Module):
    """Learned transition x' = x + dt * g(x, u, dt).

    The residual form makes the Jacobian d x'/d x = I + dt * dg/dx exact at dt -> 0.
    (The official code predicts x' directly; this is an implementation choice.)
    """

    def __init__(self, state_dim: int, joint_act_dim: int):
        super().__init__()
        self.net = _mlp(state_dim + joint_act_dim + 1, state_dim, act="adaptive")

    def rate(self, x, u, dt):
        return self.net(torch.cat([x, u, dt], -1))

    def forward(self, x, u, dt):
        return x + dt * self.rate(x, u, dt)


class EnsembleDynamics(nn.Module):
    """U1: K independently initialized dynamics models. forward/rate return the ensemble
    mean (a drop-in replacement for DynamicsNet); rate_members returns all K rates."""

    def __init__(self, state_dim: int, joint_act_dim: int, k: int = 5):
        super().__init__()
        self.members = nn.ModuleList([DynamicsNet(state_dim, joint_act_dim) for _ in range(k)])

    def rate_members(self, x, u, dt):
        return torch.stack([m.rate(x, u, dt) for m in self.members])      # (K, B, d)

    def rate(self, x, u, dt):
        return self.rate_members(x, u, dt).mean(0)

    def forward(self, x, u, dt):
        return x + dt * self.rate(x, u, dt)


class CostNet(nn.Module):
    """Learned stage cost l(x, u, dt) (official RewardNet, used for the task cost and
    the per-step constraint cost)."""

    def __init__(self, state_dim: int, joint_act_dim: int):
        super().__init__()
        self.net = _mlp(state_dim + joint_act_dim + 1, 1, act="adaptive")

    def forward(self, x, u, dt):
        return self.net(torch.cat([x, u, dt], -1))


class PolicyNet(nn.Module):
    """Decentralized actor pi_i(o_i, dt): FC128-FC128-FC64-a, ReLU then adaptive tanh.
    The output is the Gaussian mean in [-1, 1]."""

    def __init__(self, obs_dim: int, act_dim: int):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(obs_dim + 1, 128), nn.ReLU(),
                                  nn.Linear(128, 128), nn.ReLU(),
                                  nn.Linear(128, 64), AdaptiveTanh(64),
                                  nn.Linear(64, act_dim), AdaptiveTanh(act_dim))

    def forward(self, obs, dt):
        return self.body(torch.cat([obs, dt], -1))
