"""Train EPI (or its w/o-epigraph ablation) on a continuous-time MPE scenario.

Example:
    .venv/bin/python scripts/train.py --scenario formation --episodes 30000 --seed 113
Outputs go to results/runs/<name>/: log.csv (per episode), eval.csv (periodic eval),
config.json and model.pt.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from epiplus.algo.epi import EPIAgent, EPIConfig
from epiplus.algo.mappo_lag import MAPPOLagAgent, MAPPOLagConfig
from epiplus.envs.ct_mpe import CTMPE, make_spawner
from epiplus.eval.runner import evaluate, rollout


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", default="epi", choices=["epi", "mappo_lag"])
    ap.add_argument("--scenario", default="formation")
    ap.add_argument("--episodes", type=int, default=30000)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--seed", type=int, default=113)
    ap.add_argument("--dt_mode", default="dirichlet")
    ap.add_argument("--damping_mode", default="per_time")
    ap.add_argument("--noise", type=float, default=0.0)
    ap.add_argument("--eval_every", type=int, default=1000)
    ap.add_argument("--eval_episodes", type=int, default=20)
    ap.add_argument("--final_eval_episodes", type=int, default=100)
    ap.add_argument("--name", default=None)
    ap.add_argument("--out", default="results/runs")
    ap.add_argument("--threads", type=int, default=1)
    # U4 (dynamic scenes): fixed-size observations / critic state and obstacle spawns
    ap.add_argument("--obs_mode", default="official", choices=["official", "knn"])
    ap.add_argument("--state_slots", type=int, default=None)
    ap.add_argument("--spawn_prob", type=float, default=0.0, help="prob. of one mid-episode spawn")
    ap.add_argument("--preset", default=None, choices=[None, "epiplus"],
                    help="epiplus = U1 + U2 + U4 (U3, the shield, is applied at evaluation)")
    # EPIConfig overrides, e.g. --cfg epigraph=False lambda_vgi=0
    ap.add_argument("--cfg", nargs="*", default=[])
    args = ap.parse_args()
    if args.preset == "epiplus":
        args.dt_mode = "mixed" if args.dt_mode == "dirichlet" else args.dt_mode
        args.obs_mode, args.state_slots = "knn", args.state_slots or 4
        args.spawn_prob = args.spawn_prob or 0.5
        args.cfg = ["ensemble_k=5", "unc_kappa=1.0", "residual_mode=discrete"] + args.cfg
    return args


def parse_overrides(pairs):
    out = {}
    for p in pairs:
        k, v = p.split("=", 1)
        if v.lower() in ("true", "false"):
            out[k] = v.lower() == "true"
        else:
            try:
                out[k] = int(v)
            except ValueError:
                try:
                    out[k] = float(v)
                except ValueError:
                    out[k] = v
    return out


def main():
    args = parse()
    torch.set_num_threads(args.threads)
    make_env = lambda s: CTMPE(args.scenario, damping_mode=args.damping_mode, noise_std=args.noise,
                               obs_mode=args.obs_mode, state_slots=args.state_slots, seed=s)
    env = make_env(args.seed)
    if args.algo == "epi":
        cfg = EPIConfig(seed=args.seed, **parse_overrides(args.cfg))
        tag = ("epiplus" if args.preset == "epiplus" else "epi") if cfg.epigraph else "noepi"
        agent = EPIAgent(env.n, env.obs_dim, 2, cfg, state_dim=env.state_dim)
    else:
        cfg = MAPPOLagConfig(seed=args.seed, **parse_overrides(args.cfg))
        tag = "mappolag"
        agent = MAPPOLagAgent(env.n, env.obs_dim, 2, cfg)
    name = args.name or f"{tag}_{args.scenario}_s{args.seed}"
    out = Path(args.out) / name
    out.mkdir(parents=True, exist_ok=True)
    policy = lambda o, dt, explore: agent.act(o, dt, explore)
    (out / "config.json").write_text(json.dumps({"args": vars(args), "epi": asdict(cfg)}, indent=2))

    rng = np.random.default_rng(args.seed)
    spawner = make_spawner(rng, args.spawn_prob) if args.spawn_prob > 0 else None
    log_f = open(out / "log.csv", "w", newline="")
    log = None
    eval_f = open(out / "eval.csv", "w", newline="")
    ev_w = None
    t0 = time.time()
    for ep in range(1, args.episodes + 1):
        env.reset(seed=int(rng.integers(1 << 31)))
        tr = rollout(env, policy, args.steps, args.dt_mode, rng, explore=True, on_step=spawner)
        losses = agent.update(tr)
        row = {"episode": ep, "reward": tr["reward"], "violated": int(tr["violated"]),
               "collisions": tr["collisions"], "mean_dist": tr["mean_dist"],
               "final_dist": tr["final_dist"], "time_s": round(time.time() - t0, 1), **losses}
        if log is None:
            log = csv.DictWriter(log_f, fieldnames=list(row))
            log.writeheader()
        log.writerow(row)
        if ep % args.eval_every == 0 or ep == args.episodes:
            n_ev = args.final_eval_episodes if ep == args.episodes else args.eval_episodes
            # evaluation always uses the standard setting (irregular dts, no spawns)
            ev = {"episode": ep, **evaluate(make_env, policy, n_ev, args.steps, "dirichlet")}
            if ev_w is None:
                ev_w = csv.DictWriter(eval_f, fieldnames=list(ev))
                ev_w.writeheader()
            ev_w.writerow(ev)
            eval_f.flush(); log_f.flush()
            if hasattr(agent, "state_dict"):
                torch.save(agent.state_dict(), out / "model.pt")
            print(f"[{name}] ep {ep}  eval reward {ev['reward']:.1f}  viol {ev['violation_rate']:.2f}  "
                  f"dist {ev['mean_dist']:.3f}  ({time.time() - t0:.0f}s)", flush=True)
    log_f.close(); eval_f.close()


if __name__ == "__main__":
    main()
