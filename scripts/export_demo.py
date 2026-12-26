"""Export trained actor networks to JSON for the browser demo (presentation/).

    .venv/bin/python scripts/export_demo.py results/runs/epi_formation_s113 --as epi
    .venv/bin/python scripts/export_demo.py results/runs/epiplus_formation_s113 --as epiplus

Writes presentation/source/policies/<as>_<scenario>.json with each agent's layers, the
AdaptiveTanh slopes, the env settings the policy expects (observation mode etc.), and
parity test vectors (inputs and PyTorch outputs) so the page can check its own JS
forward pass against PyTorch on load.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from epiplus.algo.epi import EPIAgent
from epiplus.envs.ct_mpe import CTMPE

ROOT = Path(__file__).resolve().parents[1]


def layers_of(policy) -> list:
    """PolicyNet.body = [Lin, ReLU, Lin, ReLU, Lin, ATanh, Lin, ATanh] -> list of ops."""
    ops = []
    for m in policy.body:
        name = type(m).__name__
        if name == "Linear":
            ops.append({"op": "linear", "W": np.round(m.weight.detach().numpy(), 6).tolist(),
                        "b": np.round(m.bias.detach().numpy(), 6).tolist()})
        elif name == "ReLU":
            ops.append({"op": "relu"})
        elif name == "AdaptiveTanh":
            ops.append({"op": "atanh", "a": np.round(m.a.detach().numpy(), 6).tolist()})
        else:
            raise ValueError(name)
    return ops


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--as", dest="tag", required=True)
    ap.add_argument("--out", default=str(ROOT / "presentation" / "source" / "policies"))
    a = ap.parse_args()
    run = Path(a.run)
    cfg = json.loads((run / "config.json").read_text())["args"]
    agent = EPIAgent.from_state_dict(torch.load(run / "model.pt", weights_only=False))
    env = CTMPE(cfg["scenario"], obs_mode=cfg.get("obs_mode", "official"), seed=0)

    # parity vectors from real observations
    rng = np.random.default_rng(0)
    vecs = []
    for _ in range(5):
        env.pos = rng.uniform(-0.8, 0.8, env.pos.shape)
        env.vel = rng.uniform(-0.4, 0.4, env.vel.shape)
        obs = env.observations()
        dt = float(rng.uniform(0.03, 0.2))
        vecs.append({"obs": np.round(obs, 6).tolist(), "dt": dt,
                     "act": np.round(agent.act(obs, dt, explore=False), 6).tolist()})
    out = {"tag": a.tag, "run": run.name, "scenario": cfg["scenario"],
           "obs_mode": cfg.get("obs_mode", "official"), "k_obs": 3, "k_agents": 2,
           "agents": [layers_of(p) for p in agent.actors], "parity": vecs}
    Path(a.out).mkdir(parents=True, exist_ok=True)
    dest = Path(a.out) / f"{a.tag}_{cfg['scenario']}.json"
    dest.write_text(json.dumps(out, separators=(",", ":")))
    print(f"wrote {dest} ({dest.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
