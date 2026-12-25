"""Diagnostic: can EPI's actor update learn goal-reaching if the critic gradient is good?

Replaces grad V~ with an oracle gradient of the look-ahead cost-to-go
    V(x) = sum_i || p_i + tau * v_i - g_i ||          (tau = 0.5 s)
and keeps everything else of the actor step (Hamiltonian px . f_hat with the learned
dynamics model, lr, 1 step per episode). If the distance to goal falls, the actor path
works and the critic is the bottleneck.

    .venv/bin/python scripts/diag_oracle_actor.py --episodes 1000 --actor_iters 1
"""

import argparse

import numpy as np
import torch

from epiplus.algo.epi import EPIAgent, EPIConfig
from epiplus.envs.ct_mpe import CTMPE
from epiplus.eval.runner import evaluate, rollout


def oracle_px(x, n, goals, tau=0.5):
    """Gradient of the look-ahead cost wrt the global state [pos(2n), vel(2n), obstacles]."""
    x = x.clone().requires_grad_(True)
    pos = x[:, : 2 * n].reshape(-1, n, 2)
    vel = x[:, 2 * n: 4 * n].reshape(-1, n, 2)
    v = torch.linalg.norm(pos + tau * vel - goals[None], dim=-1).sum()
    (g,) = torch.autograd.grad(v, x)
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=1000)
    ap.add_argument("--actor_iters", type=int, default=1)
    ap.add_argument("--scenario", default="formation")
    args = ap.parse_args()
    torch.set_num_threads(1)
    env = CTMPE(args.scenario, seed=0)
    ag = EPIAgent(env.n, env.obs_dim, 2, EPIConfig(seed=0), state_dim=env.state_dim)
    goals = torch.as_tensor(env.goals(), dtype=torch.float32)
    rng = np.random.default_rng(0)
    pol = lambda o, dt, e: ag.act(o, dt, e)
    for ep in range(1, args.episodes + 1):
        env.reset(seed=int(rng.integers(1 << 31)))
        tr = rollout(env, pol, 50, rng=rng)
        f = lambda k: torch.as_tensor(tr[k], dtype=torch.float32)
        x, u, dt, obs = f("state"), f("act").reshape(50, -1), f("dt").reshape(50, 1), f("obs")
        ag._store(x, u, dt, f("next_state"), f("l") / 2, f("c"))
        for _ in range(10):   # dynamics model from replay, as in EPIAgent.update
            bx, bu, bdt, bx2, _, _ = ag._sample()
            ag._step(ag.opt_dyn, ((ag.dyn(bx, bu, bdt) - bx2) ** 2).mean(), ag.dyn.parameters())
        px = oracle_px(x, env.n, goals)
        for _ in range(args.actor_iters):
            for i in range(env.n):
                mu = ag.actors[i](obs[:, i], dt)
                a = (mu + ag.std * torch.randn_like(mu)).clamp(-1, 1)
                uj = u.clone(); uj[:, 2 * i: 2 * i + 2] = a
                loss = ((px * ag.dyn.rate(x, uj, dt)).sum(-1, keepdim=True) * dt).mean()
                ag._step(ag.opt_actor[i], loss, ag.actors[i].parameters())
        if ep % 250 == 0:
            ev = evaluate(lambda s: CTMPE(args.scenario, seed=s), pol, 20, 50)
            print(f"ep {ep}  eval dist {ev['mean_dist']:.3f}  final {ev['final_dist']:.3f}  "
                  f"viol {ev['violation_rate']:.2f}", flush=True)


if __name__ == "__main__":
    main()
