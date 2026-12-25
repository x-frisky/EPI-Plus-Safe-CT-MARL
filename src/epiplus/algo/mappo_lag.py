"""MAPPO-Lagrangian baseline (Gu et al., 2021), adapted to continuous time.

As in the EPI paper (Sec. 4.1), the discrete-time baseline is adapted to continuous time
by (a) feeding dt to the actor, (b) discounting with gamma^dt and integrating costs with dt,
and (c) adding the same HJB-style residual term to its value critics.

* Decentralized Gaussian actors pi_i(a | o_i, dt) with a learned log-std.
* Centralized critics: reward-cost critic V_l(x) and safety-cost critic V_k(x).
* Lagrange multiplier lambda >= 0 updated by dual ascent on the episode safety cost
  against the budget d:  lambda <- max(0, lambda + lr_lambda * (J_k - d)).
* PPO clipped objective on the advantage  A = -(A_l) + lambda * (-(A_k)),  normalized
  by (1 + lambda), using GAE with irregular dt.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from ..models.networks import PolicyNet, ValueNet


@dataclass
class MAPPOLagConfig:
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip: float = 0.2
    epochs: int = 5
    a_lr: float = 3e-4
    c_lr: float = 1e-3
    lambda_lr: float = 0.05
    lambda_init: float = 0.0
    cost_budget: float = 0.0      # allowed collisions (penalty units) per episode
    normal_factor: float = 2.0
    init_log_std: float = -0.5
    lambda_res: float = 0.1       # continuous-time adaptation: HJB residual weight
    grad_clip: float = 1.0
    seed: int = 0


def gae(costs: torch.Tensor, values: torch.Tensor, dts: torch.Tensor, gamma: float, lam: float):
    """GAE for costs with irregular steps. costs/values (T,), returns (adv, returns)."""
    T = costs.shape[0]
    adv = torch.zeros(T)
    last = 0.0
    for t in reversed(range(T)):
        g = gamma ** dts[t]
        v_next = values[t + 1] if t + 1 < T else 0.0
        delta = costs[t] * dts[t] + g * v_next - values[t]
        last = delta + g * lam * last
        adv[t] = last
    return adv, adv + values


class MAPPOLagAgent:
    def __init__(self, n_agents: int, obs_dim: int, act_dim: int, cfg: MAPPOLagConfig | None = None):
        self.cfg = cfg or MAPPOLagConfig()
        torch.manual_seed(self.cfg.seed)
        self.n, self.obs_dim, self.act_dim = n_agents, obs_dim, act_dim
        sd = n_agents * obs_dim
        self.actors = [PolicyNet(obs_dim, act_dim) for _ in range(n_agents)]
        self.log_std = [nn.Parameter(torch.full((act_dim,), self.cfg.init_log_std)) for _ in range(n_agents)]
        self.v_l, self.v_k = ValueNet(sd), ValueNet(sd)
        self.opt_a = [torch.optim.Adam([*a.parameters(), s], lr=self.cfg.a_lr)
                      for a, s in zip(self.actors, self.log_std)]
        self.opt_c = torch.optim.Adam([*self.v_l.parameters(), *self.v_k.parameters()], lr=self.cfg.c_lr)
        self.lam = self.cfg.lambda_init

    def _dist(self, i, o, dt):
        mu = self.actors[i](o, dt)
        return torch.distributions.Normal(mu, self.log_std[i].exp())

    @torch.no_grad()
    def act(self, obs, dt, explore=True):
        o = torch.as_tensor(obs, dtype=torch.float32)
        d = torch.full((1,), float(dt))
        out = []
        for i in range(self.n):
            dist = self._dist(i, o[i], d)
            a = dist.sample() if explore else dist.mean
            out.append(a)
        self._last_raw = torch.stack(out)
        return self._last_raw.clamp(-1, 1).numpy()

    def update(self, batch: dict) -> dict:
        c = self.cfg
        T = batch["obs"].shape[0]
        f = lambda k: torch.as_tensor(batch[k], dtype=torch.float32)
        obs, act = f("obs"), f("act")
        x, x2 = obs.reshape(T, -1), f("next_obs").reshape(T, -1)
        dt = f("dt")
        l = f("l").sum(1) / c.normal_factor                  # team task cost
        k = f("kappa").sum(1) / c.normal_factor               # team safety cost
        with torch.no_grad():
            adv_l, ret_l = gae(l, self.v_l(x)[:, 0], dt, c.gamma, c.gae_lambda)
            adv_k, ret_k = gae(k, self.v_k(x)[:, 0], dt, c.gamma, c.gae_lambda)
            old_lp = torch.stack([self._dist(i, obs[:, i], dt[:, None]).log_prob(act[:, i]).sum(-1)
                                  for i in range(self.n)], 1)
        # dual ascent on the episode safety cost
        J_k = float(f("kappa").sum() / c.normal_factor)
        self.lam = max(0.0, self.lam + c.lambda_lr * (J_k - c.cost_budget))
        adv = (-adv_l - self.lam * adv_k) / (1.0 + self.lam)   # higher is better
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        for _ in range(c.epochs):
            for i in range(self.n):
                lp = self._dist(i, obs[:, i], dt[:, None]).log_prob(act[:, i]).sum(-1)
                ratio = (lp - old_lp[:, i]).exp()
                loss = -torch.min(ratio * adv, ratio.clamp(1 - c.clip, 1 + c.clip) * adv).mean()
                self.opt_a[i].zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_([*self.actors[i].parameters(), self.log_std[i]], c.grad_clip)
                self.opt_a[i].step()
            closs = ((self.v_l(x)[:, 0] - ret_l) ** 2).mean() + ((self.v_k(x)[:, 0] - ret_k) ** 2).mean()
            if c.lambda_res > 0:   # same PDE residual term the paper adds to all baselines
                xg = x.clone().requires_grad_(True)
                gl = torch.autograd.grad(self.v_l(xg).sum(), xg, create_graph=True)[0]
                fx = (x2 - x) / dt[:, None]
                res = (gl * fx).sum(-1) + l + math.log(c.gamma) * self.v_l(xg)[:, 0]
                closs = closs + c.lambda_res * (res ** 2).mean()
            self.opt_c.zero_grad(); closs.backward()
            nn.utils.clip_grad_norm_([*self.v_l.parameters(), *self.v_k.parameters()], c.grad_clip)
            self.opt_c.step()
        return {"actor": loss.item(), "critic": closs.item(), "lambda": self.lam, "J_k": J_k}
