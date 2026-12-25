"""P0 timing benchmark: how long does one EPI training episode take on this laptop?

Mimics the official training loop (reference/epi_official/algo/main.py + epi_pinn_agent.py):
  * one rollout of 50 steps in a continuous-time MPE-like scene (N agents, double integrator)
  * one update at the end of each episode on that trajectory, per agent:
      dynamics + reward regression, 10x constraint-critic steps, return critic,
      HJB residual (needs 2nd-order autograd), VGI with a dynamics Jacobian (vmap+jacrev),
      and an actor step through the learned models.
Network sizes follow the paper's Table 2 (FC128-FC128). This is only a cost model,
not the real algorithm -- it tells us how many episodes/seeds fit in our budget.

Usage:  python scripts/benchmark_cpu.py --agents 3 --episodes 20
"""

import argparse
import json
import time

import numpy as np
import torch
from torch import nn
from torch.func import jacrev, vmap


def mlp(inp, out, hidden=(128, 128)):
    layers, d = [], inp
    for h in hidden:
        layers += [nn.Linear(d, h), nn.Tanh()]
        d = h
    layers.append(nn.Linear(d, out))
    return nn.Sequential(*layers)


def rollout(n_agents, steps, policies, rng):
    """Double-integrator agents with obstacles; returns trajectory tensors."""
    obs_dim = 4 * n_agents + 4  # pos+vel per agent, 2 obstacle positions
    pos = rng.uniform(-1, 1, (n_agents, 2))
    vel = np.zeros((n_agents, 2))
    obstacles = rng.uniform(-0.5, 0.5, (2, 2))
    xs, us, xs2, rs, cs, dts = [], [], [], [], [], []
    for _ in range(steps):
        dt = rng.uniform(0.03, 0.15)
        x = np.concatenate([pos.ravel(), vel.ravel(), obstacles.ravel()])
        xt = torch.as_tensor(x, dtype=torch.float32)
        with torch.no_grad():
            u = np.stack([p(torch.cat([xt, torch.tensor([dt])])).numpy() for p in policies])
        u = np.clip(u, -1, 1)
        vel = vel + (u - 0.25 * vel) * dt
        pos = pos + vel * dt
        x2 = np.concatenate([pos.ravel(), vel.ravel(), obstacles.ravel()])
        d_obs = np.linalg.norm(pos[:, None] - obstacles[None], axis=-1)
        xs.append(x); us.append(u.ravel()); xs2.append(x2)
        rs.append(-np.linalg.norm(pos, axis=1).sum()); cs.append(float((d_obs < 0.15).any())); dts.append(dt)
    T = lambda a: torch.as_tensor(np.array(a), dtype=torch.float32)
    return T(xs), T(us), T(xs2), T(rs)[:, None], T(cs)[:, None], T(dts)[:, None], obs_dim


class AgentNets:
    def __init__(self, obs_dim, act_dim):
        self.pi = mlp(obs_dim + 1, act_dim, (128, 128, 64))
        self.v_ret = mlp(obs_dim, 1)
        self.v_cons = mlp(obs_dim, 1)
        self.dyn = mlp(obs_dim + act_dim + 1, obs_dim)
        self.cost = mlp(obs_dim + act_dim + 1, 1)
        self.opt = torch.optim.Adam(
            [*self.pi.parameters(), *self.v_ret.parameters(), *self.v_cons.parameters(),
             *self.dyn.parameters(), *self.cost.parameters()], lr=1e-3)


def update(agent, x, u, x2, r, c, dt, z=1.0, gamma=0.99):
    xu = torch.cat([x, u, dt], -1)
    # dynamics + cost regression
    loss = ((x + agent.dyn(xu) * dt - x2) ** 2).mean() + ((agent.cost(xu) + r) ** 2).mean()
    agent.opt.zero_grad(); loss.backward(); agent.opt.step()
    # 10x constraint critic steps (as in official update())
    for _ in range(10):
        l = ((agent.v_cons(x) - c) ** 2).mean()
        agent.opt.zero_grad(); l.backward(); agent.opt.step()
    # HJB residual with grad_x V (2nd-order autograd)
    xg = x.clone().requires_grad_(True)
    v = torch.maximum(agent.v_cons(xg), agent.v_ret(xg) - z)
    (gv,) = torch.autograd.grad(v.sum(), xg, create_graph=True)
    f = agent.dyn(torch.cat([xg, u, dt], -1)).detach()
    ham = (gv * f).sum(-1, keepdim=True) + agent.cost(xu).detach() + np.log(gamma) * v
    res = torch.maximum(c - v, ham)
    l = (res ** 2).mean() + ((v - (-r)) ** 2).mean()
    agent.opt.zero_grad(); l.backward(); agent.opt.step()
    # VGI: Jacobian of learned dynamics, per sample
    def f_single(xi, ui, di):
        return agent.dyn(torch.cat([xi, ui, di])[None])[0]
    J = vmap(jacrev(f_single))(x2, u, dt)  # [B, d, d]
    xg2 = x2.clone().requires_grad_(True)
    (g_next,) = torch.autograd.grad(agent.v_ret(xg2).sum(), xg2)
    tgt = (torch.einsum("bi,bij->bj", g_next, J) * dt).detach()
    xg = x.clone().requires_grad_(True)
    (g_now,) = torch.autograd.grad(agent.v_ret(xg).sum(), xg, create_graph=True)
    l = ((g_now - tgt) ** 2).mean()
    agent.opt.zero_grad(); l.backward(); agent.opt.step()
    # actor step through learned models
    a = torch.tanh(agent.pi(torch.cat([x, dt], -1)))
    a_full = u.clone(); a_full[:, : a.shape[1]] = a
    xg = x.clone().requires_grad_(True)
    vv = agent.v_ret(xg)
    (gv,) = torch.autograd.grad(vv.sum(), xg, create_graph=True)
    fx = agent.dyn(torch.cat([x, a_full, dt], -1))
    adv = (gv * fx).sum(-1) + agent.cost(torch.cat([x, a_full, dt], -1)).squeeze(-1)
    l = adv.mean()
    agent.opt.zero_grad(); l.backward(); agent.opt.step()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agents", type=int, default=3)
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--threads", type=int, default=1)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    rng = np.random.default_rng(0)

    obs_dim = 4 * args.agents + 4
    act_dim_joint = 2 * args.agents
    agents = [AgentNets(obs_dim, 2) for _ in range(args.agents)]
    # actor of agent i outputs its own 2-D action; use joint action for models
    for a in agents:
        a.dyn = mlp(obs_dim + act_dim_joint + 1, obs_dim)
        a.cost = mlp(obs_dim + act_dim_joint + 1, 1)
        a.opt = torch.optim.Adam([*a.pi.parameters(), *a.v_ret.parameters(), *a.v_cons.parameters(),
                                  *a.dyn.parameters(), *a.cost.parameters()], lr=1e-3)

    t_roll = t_upd = 0.0
    for ep in range(args.episodes):
        t0 = time.perf_counter()
        x, u, x2, r, c, dt, _ = rollout(args.agents, args.steps, [a.pi for a in agents], rng)
        t1 = time.perf_counter()
        for a in agents:
            update(a, x, u, x2, r, c, dt)
        t2 = time.perf_counter()
        if ep > 1:  # skip warm-up
            t_roll += t1 - t0
            t_upd += t2 - t1
    n = args.episodes - 2
    per_ep = (t_roll + t_upd) / n
    out = {
        "agents": args.agents, "threads": args.threads, "steps": args.steps,
        "rollout_s_per_ep": round(t_roll / n, 4), "update_s_per_ep": round(t_upd / n, 4),
        "total_s_per_ep": round(per_ep, 4),
        "hours_for_5k_eps": round(per_ep * 5000 / 3600, 2),
        "hours_for_10k_eps": round(per_ep * 10000 / 3600, 2),
        "hours_for_30k_eps_paper": round(per_ep * 30000 / 3600, 2),
    }
    print(json.dumps(out))


if __name__ == "__main__":
    main()
