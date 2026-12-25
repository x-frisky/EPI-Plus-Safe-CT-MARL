"""Run training shards on Kaggle from the terminal (no browser needed after login).

One-time setup (opens the browser to sign in to Kaggle):
    .venv/bin/kaggle auth login

Then:
    .venv/bin/python scripts/kaggle_run.py push --group main --shard 1/3   # start a job on Kaggle
    .venv/bin/python scripts/kaggle_run.py status                          # state of all our jobs
    .venv/bin/python scripts/kaggle_run.py download                        # fetch finished results

Each job is a *private* Kaggle notebook (CPU, internet on) that clones the public GitHub
repo, runs `scripts/run_batch.py --group G --shard k/n` on Kaggle's cores and zips the
results. `download` unzips them into results/runs/, ready to commit.
Kaggle notebooks need a phone-verified account for internet access.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
JOBS = ROOT / "kaggle_jobs"                 # local job folders (git-ignored)
NOTEBOOK = ROOT / "notebooks" / "kaggle_train.ipynb"
KAGGLE = str(Path(sys.executable).parent / "kaggle")


def sh(*args, check=True) -> str:
    r = subprocess.run([KAGGLE, *args], capture_output=True, text=True)
    out = (r.stdout + r.stderr).strip()
    if check and r.returncode != 0:
        sys.exit(f"kaggle {' '.join(args)} failed:\n{out}")
    return out


def username() -> str:
    out = sh("config", "view")
    m = re.search(r"username:\s*(\S+)", out)
    if not m or m.group(1).lower() == "none":
        sys.exit("Not logged in to Kaggle. Run:  .venv/bin/kaggle auth login")
    return m.group(1)


def slug(group: str, shard: str) -> str:
    k, n = shard.split("/")
    return f"epi-plus-{group}-{k}of{n}"


def push(group: str, shard: str, timeout_h: float | None):
    user = username()
    s = slug(group, shard)
    d = JOBS / s
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    nb = json.loads(NOTEBOOK.read_text())
    src = "".join(nb["cells"][1]["source"])
    src = re.sub(r'GROUP = "[^"]*"', f'GROUP = "{group}"', src)
    src = re.sub(r'SHARD = "[^"]*"', f'SHARD = "{shard}"', src)
    nb["cells"][1]["source"] = src
    (d / "kaggle_train.ipynb").write_text(json.dumps(nb, indent=1))
    meta = {"id": f"{user}/{s}", "title": s, "code_file": "kaggle_train.ipynb",
            "language": "python", "kernel_type": "notebook", "is_private": True,
            "enable_gpu": False, "enable_tpu": False, "enable_internet": True,
            "dataset_sources": [], "competition_sources": [], "kernel_sources": [], "model_sources": []}
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    args = ["kernels", "push", "-p", str(d)]
    if timeout_h:
        args += ["-t", str(int(timeout_h * 3600))]
    print(sh(*args))
    print(f"\nStarted {user}/{s}. Check with:  .venv/bin/python scripts/kaggle_run.py status")


def jobs():
    return sorted(p.name for p in JOBS.iterdir() if (p / "kernel-metadata.json").exists()) if JOBS.exists() else []


def status():
    user = username()
    if not jobs():
        print("No jobs pushed from this machine yet.")
    for s in jobs():
        print(f"{s:28s} {sh('kernels', 'status', f'{user}/{s}', check=False)}")


def download(only: str | None):
    user = username()
    for s in jobs():
        if only and s != only:
            continue
        st = sh("kernels", "status", f"{user}/{s}", check=False)
        if "complete" not in st.lower():
            print(f"{s}: not finished yet ({st})")
            continue
        out = JOBS / s / "output"
        if out.exists():
            shutil.rmtree(out)
        out.mkdir()
        sh("kernels", "output", f"{user}/{s}", "-p", str(out))
        zips = list(out.rglob("results_*.zip"))
        if not zips:
            print(f"{s}: finished but no results zip found; see {out}")
            continue
        with zipfile.ZipFile(zips[0]) as z:
            members = [m for m in z.namelist() if m.startswith("runs/")]
            z.extractall(ROOT / "results", members)
        runs = {m.split("/")[1] for m in members if m.count("/") >= 2}
        print(f"{s}: unpacked {len(runs)} runs into results/runs/")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("push")
    p.add_argument("--group", required=True)
    p.add_argument("--shard", default="1/1")
    p.add_argument("--timeout_h", type=float, default=None, help="stop the job after this many hours")
    sub.add_parser("status")
    dl = sub.add_parser("download")
    dl.add_argument("--job", default=None)
    a = ap.parse_args()
    if a.cmd == "push":
        push(a.group, a.shard, a.timeout_h)
    elif a.cmd == "status":
        status()
    else:
        download(a.job)


if __name__ == "__main__":
    main()
