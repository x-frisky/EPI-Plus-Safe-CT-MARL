"""Collect every run in results/runs into results/summary.json (light: pandas on CSVs).

For each run: final evaluation (100 held-out episodes), a smoothed learning curve, and
eval_extra.json stress tests if present. Runs are grouped by (method, scenario) over
seeds with mean and std.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results" / "runs"
OUT = ROOT / "results" / "summary.json"

# run name -> (method, scenario, seed)
PATTERNS = [
    (r"^(epi|noepi|mappolag|epiplus|epistress)_(\w+?)_s(\d+)$", lambda m: (m[1], m[2], m[3])),
    (r"^up_(\w+?)_(\w+?)_s(\d+)$", lambda m: (f"up_{m[1]}", m[2], m[3])),
    (r"^noise([\d.]+)_(\w+?)_(\w+?)_s(\d+)$", lambda m: (f"noise{m[1]}_{m[2]}", m[3], m[4])),
    (r"^abl_(\w+?)_(\w+?)_s(\d+)$", lambda m: (f"abl_{m[1]}", m[2], m[3])),
]


def parse_name(name):
    for pat, f in PATTERNS:
        m = re.match(pat, name)
        if m:
            return f(m)
    return None


def curve(log: pd.DataFrame, points: int = 60):
    w = max(1, len(log) // points)
    g = log.groupby((log.episode - 1) // w)
    return {"episode": g.episode.max().tolist(),
            "reward": g.reward.mean().round(2).tolist(),
            "violated": g.violated.mean().round(3).tolist(),
            "mean_dist": g.mean_dist.mean().round(4).tolist()}


def main():
    per_run = {}
    for d in sorted(RUNS.iterdir()) if RUNS.exists() else []:
        key = parse_name(d.name)
        if not key or not (d / "eval.csv").exists() or not (d / "log.csv").exists():
            continue
        ev = pd.read_csv(d / "eval.csv")
        log = pd.read_csv(d / "log.csv")
        cfg = json.loads((d / "config.json").read_text())["args"] if (d / "config.json").exists() else {}
        target = cfg.get("episodes")
        if target and int(ev.episode.iloc[-1]) < int(target):
            continue  # unfinished
        rec = {"method": key[0], "scenario": key[1], "seed": int(key[2]),
               "final": ev.iloc[-1].to_dict(), "curve": curve(log),
               "train_minutes": round(float(log.time_s.iloc[-1]) / 60, 1)}
        if (d / "eval_extra.json").exists():
            rec["stress"] = json.loads((d / "eval_extra.json").read_text())
        per_run[d.name] = rec

    groups = defaultdict(list)
    for name, r in per_run.items():
        groups[(r["method"], r["scenario"])].append(r)

    def agg(vals):
        v = np.asarray(vals, float)
        return {"mean": round(float(v.mean()), 4), "std": round(float(v.std()), 4), "n": len(v)}

    summary = {}
    for (m, sc), rs in sorted(groups.items()):
        g = {"seeds": sorted(r["seed"] for r in rs)}
        for k in ("reward", "violation_rate", "collisions", "mean_dist", "final_dist"):
            g[k] = agg([r["final"][k] for r in rs])
        # mean curve over seeds (truncate to shortest)
        L = min(len(r["curve"]["episode"]) for r in rs)
        g["curve"] = {k: np.mean([r["curve"][k][:L] for r in rs], 0).round(4).tolist()
                      for k in ("reward", "violated", "mean_dist")}
        g["curve"]["episode"] = rs[0]["curve"]["episode"][:L]
        stress = [r["stress"] for r in rs if "stress" in r]
        if stress:
            g["stress"] = {}
            for setting in stress[0]:
                if isinstance(stress[0][setting], dict):
                    g["stress"][setting] = {k: agg([s[setting][k] for s in stress])
                                            for k in ("violation_rate", "mean_dist", "final_dist", "reward", "collisions")}
        summary[f"{m}|{sc}"] = g

    OUT.write_text(json.dumps({"groups": summary, "n_runs": len(per_run)}, indent=1))
    print(f"{len(per_run)} finished runs -> {len(summary)} groups -> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
