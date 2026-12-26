"""Run a group of training runs in parallel, optionally only one shard of it.

The same command works on any machine (our laptops, teammates' laptops, Kaggle, Colab):
each machine takes a different shard, so together they cover the whole group.

    # list what a group contains
    .venv/bin/python scripts/run_batch.py --group main --list
    # this machine runs shard 1 of 3, 4 runs at a time
    .venv/bin/python scripts/run_batch.py --group main --shard 1/3 --workers 4

Every run uses 1 torch thread (fastest on our benchmark) and writes to
results/runs/<name>/. Finished runs (eval.csv has the final episode) are skipped, so a
batch can be restarted safely.
"""

from __future__ import annotations

import argparse
import json
import csv
import itertools
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

SEEDS = (113, 114, 115)
MAIN_SCENARIOS = ("target", "formation", "corridor")
METHODS = {
    "epi": ["--algo", "epi"],
    "noepi": ["--algo", "epi", "--cfg", "epigraph=False"],
    "mappolag": ["--algo", "mappo_lag"],
}


def run(name, args, episodes, post_eval=False):
    return {"name": name, "args": args + ["--episodes", str(episodes), "--name", name],
            "post_eval": post_eval}


def groups() -> dict[str, list[dict]]:
    g = {}
    # Main results (paper Fig. 2/3): 3 scenarios x 3 methods x 3 seeds, full 30k episodes.
    g["main"] = [run(f"{m}_{sc}_s{s}", ["--scenario", sc, "--seed", str(s)] + a, 30000)
                 for sc, (m, a), s in itertools.product(MAIN_SCENARIOS, METHODS.items(), SEEDS)]
    # Remaining MPE tasks at 10k episodes.
    g["extra"] = [run(f"{m}_{sc}_s{s}", ["--scenario", sc, "--seed", str(s)] + a, 10000)
                  for sc, (m, a), s in itertools.product(("line", "coop_nav"), METHODS.items(), SEEDS)]
    # Critic-loss ablation (paper Fig. 5) on Formation, 10k episodes.
    abl = {"full": [], "no_res": ["use_residual=False"], "no_vgi": ["use_vgi=False"],
           "no_tgt": ["use_target=False"]}
    g["ablation"] = [run(f"abl_{k}_formation_s{s}",
                         ["--scenario", "formation", "--seed", str(s), "--cfg", *v] if v else
                         ["--scenario", "formation", "--seed", str(s)], 10000)
                     for (k, v), s in itertools.product(abl.items(), SEEDS)]
    # ---- EPI+ (our method). post_eval runs scripts/evaluate.py in the same job.
    PLUS = ["--algo", "epi", "--preset", "epiplus"]
    g["plus_main"] = [run(f"epiplus_{sc}_s{s}", ["--scenario", sc, "--seed", str(s)] + PLUS, 30000, True)
                      for sc, s in itertools.product(MAIN_SCENARIOS, SEEDS)]
    # EPI at the full budget with the same stress tests, for a like-for-like comparison.
    g["epi_stress"] = [run(f"epistress_{sc}_s{s}", ["--scenario", sc, "--seed", str(s), "--algo", "epi"],
                           30000, True) for sc, s in itertools.product(MAIN_SCENARIOS, SEEDS)]
    # Each upgrade alone vs EPI at the same 10k budget on Formation.
    ups = {"epi": [],
           "u1": ["--cfg", "ensemble_k=5", "unc_kappa=1.0"],
           "u2": ["--dt_mode", "mixed", "--cfg", "residual_mode=discrete"],
           "u4": ["--obs_mode", "knn", "--state_slots", "4", "--spawn_prob", "0.5"],
           "plus": ["--preset", "epiplus"]}
    g["plus_ablation"] = [run(f"up_{k}_formation_s{s}", ["--scenario", "formation", "--seed", str(s)] + v,
                              10000, True) for (k, v), s in itertools.product(ups.items(), SEEDS)]
    # U1 under training noise (paper App. D.2): EPI vs EPI+U1 at two noise levels.
    g["plus_noise"] = [run(f"noise{nz}_{k}_formation_s{s}",
                           ["--scenario", "formation", "--seed", str(s), "--noise", str(nz)] + v, 10000, True)
                       for nz, (k, v), s in itertools.product((0.6, 1.0), [("epi", []), ("u1", ups["u1"])], SEEDS)]
    # Tiny smoke group for testing the launcher.
    g["smoke"] = [run(f"smoke_{m}_s{s}", ["--scenario", "target", "--seed", str(s),
                                          "--eval_every", "10", "--eval_episodes", "2",
                                          "--final_eval_episodes", "2"] + a, 20)
                  for (m, a), s in itertools.product(METHODS.items(), (1,))]
    return g


def is_done(out_dir: Path, episodes: int) -> bool:
    f = out_dir / "eval.csv"
    if not f.exists():
        return False
    with open(f) as fh:
        rows = list(csv.DictReader(fh))
    return bool(rows) and int(rows[-1]["episode"]) >= episodes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", required=True, help="main | extra | ablation | smoke")
    ap.add_argument("--shard", default="1/1", help="k/n: run the k-th of n equal parts")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--out", default="results/runs")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()

    if args.group == "redo":
        # Re-run named runs from any group (list in scripts/redo.json), e.g. after a timeout.
        allruns = {r["name"]: r for g in groups().values() for r in g}
        runs = [allruns[nm] for nm in json.loads((ROOT / "scripts" / "redo.json").read_text())]
    else:
        runs = groups()[args.group]
    k, n = map(int, args.shard.split("/"))
    mine = runs[k - 1::n]
    if args.list:
        for r in runs:
            tag = "*" if r in mine else " "
            print(f"{tag} {r['name']}")
        print(f"\n{len(mine)} of {len(runs)} runs in shard {args.shard} (marked *)")
        return

    out = Path(args.out)
    todo = []
    for r in mine:
        episodes = int(r["args"][r["args"].index("--episodes") + 1])
        if is_done(out / r["name"], episodes):
            print(f"skip (done): {r['name']}")
        else:
            todo.append(r)
    print(f"{len(todo)} runs to do on {args.workers} workers", flush=True)

    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               PYTHONPATH=str(ROOT / "src") + os.pathsep + os.environ.get("PYTHONPATH", ""))

    def launch(r):
        (out / r["name"]).mkdir(parents=True, exist_ok=True)
        log = open(out / r["name"] / "stdout.log", "w")
        t0 = time.time()
        cmd = [sys.executable, str(ROOT / "scripts" / "train.py"), "--out", str(out), "--threads", "1", *r["args"]]
        code = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=ROOT)
        if code == 0 and r.get("post_eval"):
            code = subprocess.call([sys.executable, str(ROOT / "scripts" / "evaluate.py"),
                                    str(out / r["name"])], stdout=log, stderr=subprocess.STDOUT,
                                   env=env, cwd=ROOT)
        status = "ok" if code == 0 else f"FAILED (exit {code})"
        print(f"{status}: {r['name']} in {(time.time() - t0) / 60:.1f} min", flush=True)
        return code

    with ThreadPoolExecutor(args.workers) as pool:
        codes = list(pool.map(launch, todo))
    failed = sum(c != 0 for c in codes)
    print(f"done: {len(codes) - failed} ok, {failed} failed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
