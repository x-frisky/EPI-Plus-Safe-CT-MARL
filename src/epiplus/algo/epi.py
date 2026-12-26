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

from ..models.networks import CostNet, DynamicsNet, EnsembleDynamics, PolicyNet, ValueNet


# ----------------------------------------------------------------- config
@dataclass
class EPIConfig:
    gamma: float = 0.99
    a_lr: float = 1e-4            # Table 1
    c_lr: float = 1e-3
    model_lr: float = 1e-3
    z_min: float = 0.0            # Table 1: z range 0-10 for MPE
    z_max: float = 10.0
    z_bias: float = 0.02          # official 0.2; 0.02 matches our constraint scale (F6, pilot 5)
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
    # Models (Eq. 17) are plain supervised regression on observed transitions, so we train
    # them from a replay buffer with several steps per episode. With only 1 step on the 50
    # fresh samples (official), the learned dynamics keep spurious action couplings in
    # non-velocity dimensions that dominate the actor gradient (see notes/FINDINGS.md F6).
    # Critic / model input. "state": compact global state x = [pos, vel, obstacles] as in the
    # paper's Table 2 ("State (d)"). "obs": concatenated observations as in the official code.
    critic_input: str = "state"
    # Episodes are cut at T = 5 s, and the return target is the cost-to-go until the cut,
    # which depends on the time left. time_input=True gives the critics tau (time left) as an
    # input, so the target is consistent, and adds -dV/dtau to the HJB residual (F7).
    # bootstrap=True instead completes the target with gamma^tau * V(x_T); with gamma=0.99/s
    # (horizon ~100 s vs 5 s episodes) this self-bootstraps and diverged in our pilots.
    time_input: bool = True
    bootstrap: bool = False
    # ---- EPI+ upgrades (all off = EPI) ----
    # U1: ensemble of K dynamics models; the actor minimizes the pessimistic Hamiltonian
    #     mean_k(px . f_k) + unc_kappa * std_k(px . f_k).
    ensemble_k: int = 1
    unc_kappa: float = 0.0
    # U2: "discrete" replaces the first-order HJB residual by the exact one-step form
    #     (gamma^dt V~(x') - V~(x)) / dt + l, which is consistent for any dt.
    residual_mode: str = "differential"
    model_buffer: int = 50_000
    model_iters: int = 10
    model_batch: int = 256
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
    def __init__(self, n_agents: int, obs_dim: int, act_dim: int, cfg: EPIConfig | None = None,
                 state_dim: int | None = None):
        self.cfg = cfg or EPIConfig()
        torch.manual_seed(self.cfg.seed)
        self.n, self.obs_dim, self.act_dim = n_agents, obs_dim, act_dim
        if self.cfg.critic_input == "state":
            assert state_dim is not None, "critic_input='state' needs state_dim"
            self.state_dim = state_dim
        else:
            self.state_dim = n_agents * obs_dim      # official: all agents' observations
        ja = n_agents * act_dim
        c = self.cfg
        self.actors = [PolicyNet(obs_dim, act_dim) for _ in range(n_agents)]
        vdim = self.state_dim + (1 if self.cfg.time_input else 0)
        self.v_ret = [ValueNet(vdim) for _ in range(n_agents)]
        self.v_cons = [ValueNet(vdim) for _ in range(n_agents)]
        self.cost = [CostNet(self.state_dim, ja) for _ in range(n_agents)]       # task cost l_i
        self.con_cost = [CostNet(self.state_dim, ja) for _ in range(n_agents)]   # per-step c_i
        self.dyn = (EnsembleDynamics(self.state_dim, ja, c.ensemble_k) if self.cfg.ensemble_k > 1
                    else DynamicsNet(self.state_dim, ja))                        # shared model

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
        self._buf = None          # replay for the model regressions
        self._buf_n = 0
        self._rng = np.random.default_rng(c.seed)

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
    # tau = time left in the episode (s). Used as an extra critic input when time_input=True.
    def _values(self, i, x, tau=None):
        if self.cfg.time_input:
            x = torch.cat([x, tau], -1)
        return self.v_cons[i](x), self.v_ret[i](x)

    def _z(self, i, x, tau=None):
        c = self.cfg
        if not c.epigraph:
            return torch.zeros(x.shape[0], 1)
        with torch.no_grad():
            vc, vr = self._values(i, x, tau)
            return z_star(vc, vr, c.z_min, c.z_max, c.z_bias)

    def _vtilde(self, i, x, z, tau=None):
        vc, vr = self._values(i, x, tau)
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
        if c.critic_input == "state":
            x, x2 = f32("state"), f32("next_state")
        else:
            x, x2 = f32("obs").reshape(T, -1), f32("next_obs").reshape(T, -1)
        u = f32("act").reshape(T, -1)
        dt = f32("dt").reshape(T, 1)
        l = f32("l") / c.normal_factor                                     # task cost rate
        if not c.epigraph:
            l = l + c.penalty_weight * f32("kappa") / c.normal_factor
        cval = f32("c")
        G = discounted_returns(l, dt[:, 0], c.gamma)                       # (T, N)
        C = suffix_max(cval)                                               # (T, N)
        tau = torch.flip(torch.cumsum(torch.flip(dt, [0]), 0), [0])        # (T,1) time left at x
        tau2 = tau - dt                                                    # time left at x'
        if c.bootstrap:
            with torch.no_grad():
                xT, tT = x2[-1:], tau2[-1:]
                xin = torch.cat([xT, tT], -1) if c.time_input else xT
                v_end = torch.cat([v(xin) for v in self.v_ret], 1)         # (1, N)
                c_end = torch.cat([v(xin) for v in self.v_cons], 1)
                G = G + (c.gamma ** tau)[:, :1] * v_end
                if c.epigraph:
                    C = torch.maximum(C, c_end)
        self._tau, self._tau2 = tau, tau2
        logs = {}

        # Speed: networks of different agents share no parameters, so their losses are summed
        # and stepped together. Each network keeps its own gradient clipping, and Adam is
        # per-parameter, so this equals separate per-agent steps (test_merged_steps_match_*).

        # --- models (Eq. 17), trained from replay
        self._store(x, u, dt, x2, l, cval)
        cost_groups = [[*self.cost[i].parameters(), *self.con_cost[i].parameters()] for i in range(self.n)]
        for _ in range(max(1, c.model_iters)):
            bx, bu, bdt, bx2, bl, bc = self._sample()
            if isinstance(self.dyn, EnsembleDynamics):   # U1: bootstrap weights per member
                w = torch.as_tensor(self._rng.poisson(1.0, (len(self.dyn.members), bx.shape[0])),
                                    dtype=torch.float32)
                loss_dyn = sum((((m(bx, bu, bdt) - bx2) ** 2).mean(-1) * w[k]).mean()
                               for k, m in enumerate(self.dyn.members))
            else:
                loss_dyn = ((self.dyn(bx, bu, bdt) - bx2) ** 2).mean()
            lcs = [((self.cost[i](bx, bu, bdt)[:, 0] - bl[:, i]) ** 2).mean() +
                   ((self.con_cost[i](bx, bu, bdt)[:, 0] - bc[:, i]) ** 2).mean() for i in range(self.n)]
            self._multi_step([self.opt_dyn, *self.opt_cost], loss_dyn + sum(lcs),
                             [list(self.dyn.parameters()), *cost_groups])
        logs["dyn"] = loss_dyn.item()
        logs["cost"] = lcs[-1].item()

        # --- critic
        if c.epigraph:
            xin = torch.cat([x, tau], -1) if c.time_input else x
            for _ in range(c.cons_iters):     # official const_training x10
                lcons = sum(((self.v_cons[i](xin)[:, 0] - C[:, i]) ** 2).mean() for i in range(self.n))
                self._multi_step(self.opt_cons, lcons, [list(v.parameters()) for v in self.v_cons])
        for _ in range(c.critic_iters):
            total = 0.0
            for i in range(self.n):
                loss, parts = self._critic_loss(i, x, x2, u, dt, l[:, i:i + 1], cval[:, i:i + 1],
                                                G[:, i:i + 1], C[:, i:i + 1])
                total = total + loss
            groups = [[*self.v_ret[i].parameters(), *self.v_cons[i].parameters()] for i in range(self.n)]
            self._multi_step([*self.opt_ret, *self.opt_cons], total, groups)
        logs.update(parts)

        # --- actor (Eq. 18-19)
        obs = f32("obs")
        actor_losses = [self._actor_loss(i, obs, x, u, dt) for i in range(self.n)]
        self._multi_step(self.opt_actor, sum(actor_losses), [list(a.parameters()) for a in self.actors])
        logs["actor"] = actor_losses[-1].item()
        with torch.no_grad():
            z0 = self._z(0, x, tau)
            logs["z_star_mean"] = float(z0.mean())
            vc, vr = self._values(0, x, tau)
            logs["ret_branch_frac"] = float(return_branch_mask(vc, vr, z0).mean()) if c.epigraph else 1.0
        self.episodes += 1
        return logs

    def _critic_loss(self, i, x, x2, u, dt, l_i, c_i, G_i, C_i):
        c = self.cfg
        tau = self._tau
        total, parts = 0.0, {}
        z = self._z(i, x, tau)
        # (ii) target loss (Eq. 11), plus the two branch regressions used by the official code
        if c.use_target:
            vc, vr = self._values(i, x, tau)
            vt = epigraph_value(vc, vr, z) if c.epigraph else vr
            tgt = torch.maximum(C_i, G_i - z) if c.epigraph else G_i
            l_t = ((vt - tgt) ** 2).mean() + ((vr - G_i) ** 2).mean()
            total = total + c.lambda_tgt * l_t
            parts["target"] = l_t.item()
        # (i) HJB residual (Eq. 10); f from data as in the official code. With time_input the
        # value is V(x, tau) and tau decreases at rate 1, adding -dV/dtau (finite-horizon HJB).
        if c.use_residual and c.residual_mode == "discrete":
            # U2: exact one-step residual, consistent for any dt (no first-order f, no grads)
            vt, mask = self._vtilde(i, x, z, tau)
            vt2, _ = self._vtilde(i, x2, z, self._tau2)
            ham = (c.gamma ** dt * vt2 - vt) / dt + mask * l_i
            res = torch.maximum(c_i - vt, ham) if c.epigraph else ham
            l_r = (res ** 2).mean()
            total = total + c.lambda_res * l_r
            parts["residual"] = l_r.item()
        elif c.use_residual:
            xg = x.clone().requires_grad_(True)
            tg = tau.clone().requires_grad_(True)
            vt, mask = self._vtilde(i, xg, z, tg)
            gx, gt = torch.autograd.grad(vt.sum(), [xg, tg], create_graph=True, allow_unused=True)
            f = (x2 - x) / dt
            ham = (gx * f).sum(-1, keepdim=True) + mask * l_i + self.log_gamma * vt
            if c.time_input:
                ham = ham - gt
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
        tau, tau2 = self._tau, self._tau2
        # target: grad[(chi l + (1 - chi) c)] dt + gamma^dt  J^T grad V~(x')
        xg = x.clone().requires_grad_(True)
        with torch.no_grad():
            vc0, vr0 = self._values(i, x, tau)
            chi = return_branch_mask(vc0, vr0, z) if c.epigraph else torch.ones_like(vr0)
        stage = chi * self.cost[i](xg, u, dt) + (1 - chi) * self.con_cost[i](xg, u, dt)
        (g_stage,) = torch.autograd.grad(stage.sum(), xg)
        x2g = x2.clone().requires_grad_(True)
        vt2, _ = self._vtilde(i, x2g, self._z(i, x2, tau2), tau2)
        (g_next,) = torch.autograd.grad(vt2.sum(), x2g)
        xd = x.clone().requires_grad_(True)
        if c.vgi_jacobian == "transition":   # d x'/dx of the learned transition (correct recursion)
            out = self.dyn(xd, u, dt)
        else:                                 # official: Jacobian of the rate f = (x' - x)/dt
            out = self.dyn.rate(xd, u, dt)
        (jtv,) = torch.autograd.grad(out, xd, grad_outputs=g_next)
        target = (g_stage * dt + c.gamma ** dt * jtv).detach()
        xg2 = x.clone().requires_grad_(True)
        vt, _ = self._vtilde(i, xg2, z, tau)
        (gv,) = torch.autograd.grad(vt.sum(), xg2, create_graph=True)
        return ((gv - target) ** 2).mean()

    def _actor_step(self, i, obs, x, u, dt):
        loss = self._actor_loss(i, obs, x, u, dt)
        self._step(self.opt_actor[i], loss, self.actors[i].parameters())
        return loss.item()

    def _actor_loss(self, i, obs, x, u, dt):
        c = self.cfg
        tau = self._tau
        z = self._z(i, x, tau)
        xg = x.clone().requires_grad_(True)
        vt, mask = self._vtilde(i, xg, z, tau)
        (px,) = torch.autograd.grad(vt.sum(), xg)
        px, vt = px.detach(), vt.detach()
        mu = self.actors[i](obs[:, i], dt)
        a = (mu + self.std * torch.randn_like(mu)).clamp(-1, 1)
        uj = u.clone()
        uj[:, i * self.act_dim:(i + 1) * self.act_dim] = a
        if isinstance(self.dyn, EnsembleDynamics) and c.unc_kappa > 0:
            # U1: pessimistic Hamiltonian over the ensemble
            hk = (px[None] * self.dyn.rate_members(x, uj, dt)).sum(-1, keepdim=True)   # (K, B, 1)
            drift = hk.mean(0) + c.unc_kappa * hk.std(0)
        else:
            drift = (px * self.dyn.rate(x, uj, dt)).sum(-1, keepdim=True)
        ham = drift + mask * self.cost[i](x, uj, dt) + self.log_gamma * vt
        if c.epigraph and c.actor_con_term:
            ham = ham + (1 - mask) * self.con_cost[i](x, uj, dt)
        return (ham * dt).mean()

    def _store(self, *arrs):
        cap = self.cfg.model_buffer
        if self._buf is None:
            self._buf = [torch.zeros((cap, *a.shape[1:])) for a in arrs]
        T = arrs[0].shape[0]
        idx = (self._buf_n + torch.arange(T)) % cap
        for b, a in zip(self._buf, arrs):
            b[idx] = a.detach()
        self._buf_n += T

    def _sample(self):
        n = min(self._buf_n, self.cfg.model_buffer)
        idx = torch.as_tensor(self._rng.integers(0, n, min(n, self.cfg.model_batch)))
        return [b[idx] for b in self._buf]

    def _multi_step(self, opts, loss, groups):
        """One backward for networks with disjoint parameters; clip each group separately."""
        for o in opts:
            o.zero_grad()
        loss.backward()
        for g in groups:
            nn.utils.clip_grad_norm_(g, self.cfg.grad_clip)
        for o in opts:
            o.step()

    def _step(self, opt, loss, params):
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(list(params), self.cfg.grad_clip)
        opt.step()

    # ----------------------------------------------------------- io
    def state_dict(self) -> dict:
        return {"cfg": self.cfg.__dict__, "n": self.n, "obs_dim": self.obs_dim, "act_dim": self.act_dim,
                "state_dim": self.state_dim,
                "actors": [a.state_dict() for a in self.actors],
                "v_ret": [v.state_dict() for v in self.v_ret], "v_cons": [v.state_dict() for v in self.v_cons],
                "cost": [m.state_dict() for m in self.cost], "con_cost": [m.state_dict() for m in self.con_cost],
                "dyn": self.dyn.state_dict()}

    @classmethod
    def from_state_dict(cls, d: dict) -> "EPIAgent":
        c = dict(d["cfg"])
        # checkpoints saved before the F6/F7 fixes have no such keys: they used the paper's
        # observation-input critics without the time-left input
        c.setdefault("critic_input", "obs")
        c.setdefault("time_input", False)
        cfg = EPIConfig(**{k: v for k, v in c.items() if k in EPIConfig.__dataclass_fields__})
        ag = cls(d["n"], d["obs_dim"], d["act_dim"], cfg, state_dim=d.get("state_dim"))
        for key in ("actors", "v_ret", "v_cons", "cost", "con_cost"):
            for m, s in zip(getattr(ag, key), d[key]):
                m.load_state_dict(s)
        ag.dyn.load_state_dict(d["dyn"])
        return ag
