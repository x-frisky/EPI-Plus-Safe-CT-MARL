"""EPI: epigraph-based PINN actor-critic for safe continuous-time MARL.

Implements Algorithm 1 of Wang et al. (ICLR 2026). Equation numbers refer to the paper.
Where the paper leaves a detail open, we follow the official code
(reference/epi_official/algo/epigraph_pinn/epi_pinn_agent.py) and say so in a comment.

One update per episode, on that episode's trajectory (as in the official main.py):
    1. return targets G_t = sum_k gamma^(t_k - t) l_k dt_k     (official compute_discounted_returns)
       constraint targets C_t = max_{k >= t} c_k             (suffix max, Eq. 3)
    2. outer step: z*(x) = smallest z with max{V_cons, V_ret - z} <= 0          (Eq. 8)
    3. dynamics / cost models by regression                                  (Eq. 17)
    4. critic: lambda_res * Residual (Eq. 10) + lambda_tgt * Target (Eq. 11)
               + lambda_vgi * VGI (Eq. 12)                                   (Eq. 13)
    5. actor: minimize the epigraph Hamiltonian with learned models          (Eq. 18-19)

Setting epigraph=False gives the paper's "w/o epigraph" ablation (Fig. 8): the collision
penalty is added to the cost and a single value function is learned.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn

from ..models.networks import CostNet, DynamicsNet, PolicyNet, ValueNet


# ----------------------------------------------------------------- config
@dataclass
class EPIConfig:
    gamma: float = 0.99
    a_lr: float = 1e-4            # Table 1
    c_lr: float = 1e-3
    model_lr: float = 1e-3
    z_min: float = 0.0            # Table 1: z range 0-10 for MPE
    z_max: float = 10.0
    z_bias: float = 0.2           # official --z_bias
    normal_factor: float = 2.0    # official: task cost l = distance / normal_factor
    lambda_res: float = 1.0
    lambda_tgt: float = 1.0
    lambda_vgi: float = 1.0
    cons_iters: int = 10          # official: 10 constraint-critic steps per update
    critic_iters: int = 1
    action_var: float = 0.1       # official cov = 0.1 * I
    grad_clip: float = 1.0
    epigraph: bool = True         # False -> "w/o epigraph" ablation
    penalty_weight: float = 1.0   # ablation: l + penalty_weight * kappa / normal_factor
    actor_con_term: bool = True   # official adds the learned constraint cost on the constraint branch
    vgi_jacobian: str = "transition"  # "transition" (d x'/dx, correct) or "official" (d f/dx)
    use_residual: bool = True
    use_target: bool = True
    use_vgi: bool = True
    seed: int = 0
    extra: dict = field(default_factory=dict)


# ------------------------------------------------------- pure math helpers
def discounted_returns(costs: torch.Tensor, dts: torch.Tensor, gamma: float) -> torch.Tensor:
    """G_t = l_t dt_t + gamma^dt_t G_{t+1}, G_T = 0.  costs (T, ...), dts (T,) -> (T, ...)."""
    out = torch.zeros_like(costs)
    run = torch.zeros_like(costs[0])
    for t in reversed(range(costs.shape[0])):
        run = costs[t] * dts[t] + gamma ** dts[t] * run
        out[t] = run
    return out


def suffix_max(c: torch.Tensor) -> torch.Tensor:
    """C_t = max_{k >= t} c_k along dim 0."""
    return torch.flip(torch.cummax(torch.flip(c, [0]), 0).values, [0])


def z_star(v_cons: torch.Tensor, v_ret: torch.Tensor, z_min: float, z_max: float,
           bias: float = 0.0) -> torch.Tensor:
    """Eq. 8, per state: z* = min{z : max(V_cons, V_ret - z) <= 0}.
    Feasible (V_cons <= 0): z* = V_ret (+ bias).  Infeasible (V_cons > 0): no z works, so
    z* sits at the clip bound z_max (paper App. D.4). Then clip to [z_min, z_max]."""
    z = torch.where(v_cons > 0, torch.full_like(v_ret, z_max), v_ret + bias)
    return z.clamp(z_min, z_max)


def epigraph_value(v_cons, v_ret, z):
    """Eq. 9: V~(x, z) = max{V_cons(x), V_ret(x) - z}."""
    return torch.maximum(v_cons, v_ret - z)


def return_branch_mask(v_cons, v_ret, z):
    """1 where the return branch is active (V_ret - z > V_cons). Then dV~/dz = -1, else 0."""
    return (v_ret - z > v_cons).float()


# ------------------------------------------------------------------ agent
class EPIAgent:
    def __init__(self, n_agents: int, obs_dim: int, act_dim: int, cfg: EPIConfig | None = None):
        self.cfg = cfg or EPIConfig()
        torch.manual_seed(self.cfg.seed)
        self.n, self.obs_dim, self.act_dim = n_agents, obs_dim, act_dim
        self.state_dim = n_agents * obs_dim          # critic input: all agents' observations (official)
        ja = n_agents * act_dim
        c = self.cfg
        self.actors = [PolicyNet(obs_dim, act_dim) for _ in range(n_agents)]
        self.v_ret = [ValueNet(self.state_dim) for _ in range(n_agents)]
        self.v_cons = [ValueNet(self.state_dim) for _ in range(n_agents)]
        self.cost = [CostNet(self.state_dim, ja) for _ in range(n_agents)]       # task cost l_i
        self.con_cost = [CostNet(self.state_dim, ja) for _ in range(n_agents)]   # per-step c_i
        self.dyn = DynamicsNet(self.state_dim, ja)                               # shared model

        adam = torch.optim.Adam
        self.opt_actor = [adam(a.parameters(), lr=c.a_lr) for a in self.actors]
        self.opt_ret = [adam(v.parameters(), lr=c.c_lr) for v in self.v_ret]
        self.opt_cons = [adam(v.parameters(), lr=c.c_lr) for v in self.v_cons]
        self.opt_cost = [adam([*a.parameters(), *b.parameters()], lr=c.model_lr)
                         for a, b in zip(self.cost, self.con_cost)]
        self.opt_dyn = adam(self.dyn.parameters(), lr=c.model_lr)
        self.std = math.sqrt(c.action_var)
        self.log_gamma = math.log(c.gamma)
        self.episodes = 0

    # ---------------------------------------------------------- acting
    @torch.no_grad()
    def act(self, obs: np.ndarray, dt: float, explore: bool = True) -> np.ndarray:
        o = torch.as_tensor(obs, dtype=torch.float32)
        d = torch.full((1,), float(dt))
        out = []
        for i, pi in enumerate(self.actors):
            mu = pi(o[i], d)
            a = mu + self.std * torch.randn_like(mu) if explore else mu
            out.append(a.clamp(-1, 1))
        return torch.stack(out).numpy()

    # ------------------------------------------------------ value pieces
    def _values(self, i, x):
        return self.v_cons[i](x), self.v_ret[i](x)

    def _z(self, i, x):
        c = self.cfg
        if not c.epigraph:
            return torch.zeros(x.shape[0], 1)
        with torch.no_grad():
            vc, vr = self._values(i, x)
            return z_star(vc, vr, c.z_min, c.z_max, c.z_bias)

    def _vtilde(self, i, x, z):
        vc, vr = self._values(i, x)
        if not self.cfg.epigraph:
            return vr, torch.ones_like(vr)
        mask = return_branch_mask(vc.detach(), vr.detach(), z)
        return epigraph_value(vc, vr, z), mask

    # ------------------------------------------------------------ update
    def update(self, batch: dict) -> dict:
        """batch: obs (T,N,o), act (T,N,a), next_obs (T,N,o), l (T,N), kappa (T,N),
        c (T,N), dt (T,) -- one episode."""
        c = self.cfg
        T = batch["obs"].shape[0]
        f32 = lambda k: torch.as_tensor(batch[k], dtype=torch.float32)
        x, x2 = f32("obs").reshape(T, -1), f32("next_obs").reshape(T, -1)
        u = f32("act").reshape(T, -1)
        dt = f32("dt").reshape(T, 1)
        l = f32("l") / c.normal_factor                                     # task cost rate
        if not c.epigraph:
            l = l + c.penalty_weight * f32("kappa") / c.normal_factor
        cval = f32("c")
        G = discounted_returns(l, dt[:, 0], c.gamma)                       # (T, N)
        C = suffix_max(cval)                                               # (T, N)
        logs = {}

        # --- models (Eq. 17)
        loss_dyn = ((self.dyn(x, u, dt) - x2) ** 2).mean()
        self._step(self.opt_dyn, loss_dyn, self.dyn.parameters())
        logs["dyn"] = loss_dyn.item()
        for i in range(self.n):
            lc = ((self.cost[i](x, u, dt)[:, 0] - l[:, i]) ** 2).mean() + \
                 ((self.con_cost[i](x, u, dt)[:, 0] - cval[:, i]) ** 2).mean()
            self._step(self.opt_cost[i], lc, [*self.cost[i].parameters(), *self.con_cost[i].parameters()])
        logs["cost"] = lc.item()

        # --- critic
        for i in range(self.n):
            if c.epigraph:
                for _ in range(c.cons_iters):     # official const_training x10
                    lcons = ((self.v_cons[i](x)[:, 0] - C[:, i]) ** 2).mean()
                    self._step(self.opt_cons[i], lcons, self.v_cons[i].parameters())
            for _ in range(c.critic_iters):
                loss, parts = self._critic_loss(i, x, x2, u, dt, l[:, i:i + 1], cval[:, i:i + 1],
                                                G[:, i:i + 1], C[:, i:i + 1])
                params = [*self.v_ret[i].parameters(), *self.v_cons[i].parameters()]
                self.opt_ret[i].zero_grad(); self.opt_cons[i].zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(params, c.grad_clip)
                self.opt_ret[i].step(); self.opt_cons[i].step()
        logs.update(parts)

        # --- actor (Eq. 18-19)
        for i in range(self.n):
            logs["actor"] = self._actor_step(i, f32("obs"), x, u, dt)
        with torch.no_grad():
            logs["z_star_mean"] = float(self._z(0, x).mean())
            vc, vr = self._values(0, x)
            logs["ret_branch_frac"] = float(return_branch_mask(vc, vr, self._z(0, x)).mean()) if c.epigraph else 1.0
        self.episodes += 1
        return logs

    def _critic_loss(self, i, x, x2, u, dt, l_i, c_i, G_i, C_i):
        c = self.cfg
        total, parts = 0.0, {}
        z = self._z(i, x)
        # (ii) target loss (Eq. 11), plus the two branch regressions used by the official code
        if c.use_target:
            vc, vr = self._values(i, x)
            vt = epigraph_value(vc, vr, z) if c.epigraph else vr
            tgt = torch.maximum(C_i, G_i - z) if c.epigraph else G_i
            l_t = ((vt - tgt) ** 2).mean() + ((vr - G_i) ** 2).mean()
            total = total + c.lambda_tgt * l_t
            parts["target"] = l_t.item()
        # (i) HJB residual (Eq. 10); f from data as in the official code
        if c.use_residual:
            xg = x.clone().requires_grad_(True)
            vt, mask = self._vtilde(i, xg, z)
            (gx,) = torch.autograd.grad(vt.sum(), xg, create_graph=True)
            f = (x2 - x) / dt
            ham = (gx * f).sum(-1, keepdim=True) + mask * l_i + self.log_gamma * vt
            res = torch.maximum(c_i - vt, ham) if c.epigraph else ham
            l_r = (res ** 2).mean()
            total = total + c.lambda_res * l_r
            parts["residual"] = l_r.item()
        # (iii) value-gradient iteration (Eq. 12)
        if c.use_vgi:
            l_v = self._vgi_loss(i, x, x2, u, dt, z)
            total = total + c.lambda_vgi * l_v
            parts["vgi"] = l_v.item()
        return total, parts

    def _vgi_loss(self, i, x, x2, u, dt, z):
        c = self.cfg
        # target: grad[(chi l + (1 - chi) c)] dt + gamma^dt  J^T grad V~(x')
        xg = x.clone().requires_grad_(True)
        with torch.no_grad():
            vc0, vr0 = self._values(i, x)
            chi = return_branch_mask(vc0, vr0, z) if c.epigraph else torch.ones_like(vr0)
        stage = chi * self.cost[i](xg, u, dt) + (1 - chi) * self.con_cost[i](xg, u, dt)
        (g_stage,) = torch.autograd.grad(stage.sum(), xg)
        x2g = x2.clone().requires_grad_(True)
        vt2, _ = self._vtilde(i, x2g, self._z(i, x2))
        (g_next,) = torch.autograd.grad(vt2.sum(), x2g)
        xd = x.clone().requires_grad_(True)
        if c.vgi_jacobian == "transition":   # d x'/dx of the learned transition (correct recursion)
            out = self.dyn(xd, u, dt)
        else:                                 # official: Jacobian of the rate f = (x' - x)/dt
            out = self.dyn.rate(xd, u, dt)
        (jtv,) = torch.autograd.grad(out, xd, grad_outputs=g_next)
        target = (g_stage * dt + c.gamma ** dt * jtv).detach()
        xg2 = x.clone().requires_grad_(True)
        vt, _ = self._vtilde(i, xg2, z)
        (gv,) = torch.autograd.grad(vt.sum(), xg2, create_graph=True)
        return ((gv - target) ** 2).mean()

    def _actor_step(self, i, obs, x, u, dt):
        c = self.cfg
        z = self._z(i, x)
        xg = x.clone().requires_grad_(True)
        vt, mask = self._vtilde(i, xg, z)
        (px,) = torch.autograd.grad(vt.sum(), xg)
        px, vt = px.detach(), vt.detach()
        mu = self.actors[i](obs[:, i], dt)
        a = (mu + self.std * torch.randn_like(mu)).clamp(-1, 1)
        uj = u.clone()
        uj[:, i * self.act_dim:(i + 1) * self.act_dim] = a
        f_hat = self.dyn.rate(x, uj, dt)
        ham = (px * f_hat).sum(-1, keepdim=True) + mask * self.cost[i](x, uj, dt) + self.log_gamma * vt
        if c.epigraph and c.actor_con_term:
            ham = ham + (1 - mask) * self.con_cost[i](x, uj, dt)
        loss = (ham * dt).mean()
        self._step(self.opt_actor[i], loss, self.actors[i].parameters())
        return loss.item()

    def _step(self, opt, loss, params):
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(list(params), self.cfg.grad_clip)
        opt.step()

    # ----------------------------------------------------------- io
    def state_dict(self) -> dict:
        return {"cfg": self.cfg.__dict__, "n": self.n, "obs_dim": self.obs_dim, "act_dim": self.act_dim,
                "actors": [a.state_dict() for a in self.actors],
                "v_ret": [v.state_dict() for v in self.v_ret], "v_cons": [v.state_dict() for v in self.v_cons],
                "cost": [m.state_dict() for m in self.cost], "con_cost": [m.state_dict() for m in self.con_cost],
                "dyn": self.dyn.state_dict()}

    @classmethod
    def from_state_dict(cls, d: dict) -> "EPIAgent":
        cfg = EPIConfig(**d["cfg"])
        ag = cls(d["n"], d["obs_dim"], d["act_dim"], cfg)
        for key in ("actors", "v_ret", "v_cons", "cost", "con_cost"):
            for m, s in zip(getattr(ag, key), d[key]):
                m.load_state_dict(s)
        ag.dyn.load_state_dict(d["dyn"])
        return ag
