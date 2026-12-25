"""Stress-test trained EPI / EPI+ policies (100 held-out episodes per setting).

    .venv/bin/python scripts/evaluate.py results/runs/epi_formation_s113 [more run dirs...]

For every run directory (with config.json and model.pt) it measures:
  standard      irregular dts (as in training), no shield
  shield        same, with the U3 CBF shield on the actions
  dt_<v>        fixed decision interval v for the same 5 s of physical time (paper Fig. 12)
  noise_<s>     process noise std s (paper App. D.2)
  spawn         one obstacle spawned on an agent's path mid-episode (U4)
  spawn_shield  spawn + shield
and writes <run>/eval_extra.json.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from epiplus.algo.epi import EPIAgent
from epiplus.envs.ct_mpe import CTMPE, make_spawner
from epiplus.eval.runner import evaluate
from epiplus.safety.cbf_shield import CBFShield

DTS = (0.03, 0.05, 0.1, 0.15, 0.2)
NOISES = (0.3, 0.6, 1.0)


def eval_run(run: Path, n_eval: int, quick: bool = False) -> dict:
    cfg = json.loads((run / "config.json").read_text())["args"]
    agent = EPIAgent.from_state_dict(torch.load(run / "model.pt", weights_only=False))
    pol = lambda o, dt, e: agent.act(o, dt, e)

    def factory(noise=0.0):
        return lambda s: CTMPE(cfg["scenario"], damping_mode=cfg.get("damping_mode", "per_time"),
                               noise_std=noise, obs_mode=cfg.get("obs_mode", "official"),
                               state_slots=cfg.get("state_slots"), seed=s)

    shield = CBFShield()
    out = {"run": run.name, "scenario": cfg["scenario"], "n_eval": n_eval}
    out["standard"] = evaluate(factory(), pol, n_eval, 50, "dirichlet")
    out["shield"] = evaluate(factory(), pol, n_eval, 50, "dirichlet", action_filter=shield)
    if quick:
        return out
    for dt in DTS:
        n = int(round(5.0 / dt))
        out[f"dt_{dt}"] = evaluate(factory(), pol, n_eval, n, dts=np.full(n, dt))
    for s in NOISES:
        out[f"noise_{s}"] = evaluate(factory(s), pol, n_eval, 50, "dirichlet")
    sp = make_spawner(np.random.default_rng(7), prob=1.0)
    out["spawn"] = evaluate(factory(), pol, n_eval, 50, "dirichlet", on_step=sp)
    sp = make_spawner(np.random.default_rng(7), prob=1.0)
    out["spawn_shield"] = evaluate(factory(), pol, n_eval, 50, "dirichlet", on_step=sp, action_filter=shield)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--n_eval", type=int, default=100)
    ap.add_argument("--quick", action="store_true", help="only standard + shield")
    ap.add_argument("--threads", type=int, default=1)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    for r in map(Path, a.runs):
        if not (r / "model.pt").exists():
            print(f"skip {r}: no model.pt", file=sys.stderr)
            continue
        t0 = time.time()
        res = eval_run(r, a.n_eval, a.quick)
        (r / "eval_extra.json").write_text(json.dumps(res, indent=1))
        s, sh = res["standard"], res["shield"]
        print(f"{r.name}: viol {s['violation_rate']:.2f} -> {sh['violation_rate']:.2f} with shield, "
              f"dist {s['mean_dist']:.3f} -> {sh['mean_dist']:.3f}  ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
