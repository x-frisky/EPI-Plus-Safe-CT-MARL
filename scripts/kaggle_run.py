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


def remote(s: str) -> str:
    """Kaggle turns '_' into '-' in notebook slugs."""
    return s.replace("_", "-")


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
        print(f"{s:28s} {sh('kernels', 'status', f'{user}/{remote(s)}', check=False)}")


def download(only: str | None, any_state: bool = False) -> int:
    """Fetch results of finished jobs. With any_state, also jobs that errored or timed out
    (their finished runs are in the output folder's runs/). Returns the number of runs."""
    user = username()
    total = 0
    for s in jobs():
        if only and s != only:
            continue
        st = sh("kernels", "status", f"{user}/{remote(s)}", check=False)
        if "complete" not in st.lower() and not any_state:
            print(f"{s}: not finished yet ({st})")
            continue
        out = JOBS / s / "output"
        if out.exists():
            shutil.rmtree(out)
        out.mkdir()
        sh("kernels", "output", f"{user}/{remote(s)}", "-p", str(out), check=False)
        zips = list(out.rglob("results_*.zip"))
        runs = set()
        if zips:
            with zipfile.ZipFile(zips[0]) as z:
                members = [m for m in z.namelist() if m.startswith("runs/")]
                z.extractall(ROOT / "results", members)
                if "pytest.xml" in z.namelist():
                    (ROOT / "results" / f"pytest_{s}.xml").write_bytes(z.read("pytest.xml"))
            runs = {m.split("/")[1] for m in members if m.count("/") >= 2}
        else:  # no zip (timeout): take the run folders written straight to the output
            for d in out.rglob("runs/*"):
                if d.is_dir() and (d / "eval.csv").exists():
                    dst = ROOT / "results" / "runs" / d.name
                    shutil.rmtree(dst, ignore_errors=True)
                    shutil.copytree(d, dst)
                    runs.add(d.name)
        print(f"{s}: unpacked {len(runs)} runs into results/runs/", flush=True)
        total += len(runs)
    return total


QUEUE = JOBS / "queue.json"
MAX_SESSIONS = 5   # Kaggle: "Maximum batch CPU session count of 5"


def _load_queue():
    return json.loads(QUEUE.read_text()) if QUEUE.exists() else []


def _save_queue(q):
    JOBS.mkdir(exist_ok=True)
    QUEUE.write_text(json.dumps(q, indent=1))


def enqueue(specs):
    q = _load_queue()
    for s in specs:
        g, sh_ = s.split(":")
        if {"group": g, "shard": sh_} not in q:
            q.append({"group": g, "shard": sh_})
    _save_queue(q)
    print(f"queue: {len(q)} jobs waiting")


def _state(user, s):
    st = sh("kernels", "status", f"{user}/{remote(s)}", check=False).lower()
    if "not found" in st:
        return "missing"   # folder written but the push was refused (session limit)
    for k in ("complete", "error", "cancel", "running", "queued"):
        if k in st:
            return k
    return "unknown"


def daemon(interval_min: float):
    """Keep <= MAX_SESSIONS jobs running, push queued shards as slots free, download
    finished results. Exits when the queue is empty and every job is finished."""
    import time
    user = username()
    seen_err = {}
    while True:
        states = {s: _state(user, s) for s in jobs()}
        for s, v in list(states.items()):   # Kaggle's status API sometimes reports a running
            if v in ("error", "cancel"):     # job as an error once: require it twice in a row
                seen_err[s] = seen_err.get(s, 0) + 1
                if seen_err[s] < 2:
                    states[s] = "running"
            else:
                seen_err.pop(s, None)
        active = [s for s, v in states.items() if v in ("running", "queued", "unknown")]
        for s, v in states.items():
            marker = JOBS / s / "downloaded"
            if v == "complete" and not marker.exists():
                download(s)
                if list((JOBS / s / "output").rglob("results_*.zip")):
                    marker.write_text("ok")
            if v in ("error", "cancel") and not (JOBS / s / "reported").exists():
                print(f"[daemon] {s} ended with status {v}", flush=True)
                download(s, any_state=True)
                (JOBS / s / "reported").write_text(v)
        q = _load_queue()
        while q and len(active) < MAX_SESSIONS:
            job = q.pop(0)
            try:
                push(job["group"], job["shard"], 11.5)
                active.append(slug(job["group"], job["shard"]))
            except SystemExit as e:
                print(f"[daemon] push failed, will retry: {e}", flush=True)
                q.insert(0, job)
                break
        _save_queue(q)
        print(f"[daemon] {time.strftime('%H:%M')} active={len(active)} queued={len(q)} "
              f"done={sum(v == 'complete' for v in states.values())}", flush=True)
        if not q and not active:
            print("[daemon] all jobs finished", flush=True)
            return
        time.sleep(interval_min * 60)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("enqueue")
    e.add_argument("specs", nargs="+", help="group:k/n, e.g. main:6/7")
    d = sub.add_parser("daemon")
    d.add_argument("--interval_min", type=float, default=5)
    p = sub.add_parser("push")
    p.add_argument("--group", required=True)
    p.add_argument("--shard", default="1/1")
    p.add_argument("--timeout_h", type=float, default=None, help="stop the job after this many hours")
    sub.add_parser("status")
    dl = sub.add_parser("download")
    dl.add_argument("--job", default=None)
    a = ap.parse_args()
    if a.cmd == "enqueue":
        enqueue(a.specs)
    elif a.cmd == "daemon":
        daemon(a.interval_min)
    elif a.cmd == "push":
        push(a.group, a.shard, a.timeout_h)
    elif a.cmd == "status":
        status()
    else:
        download(a.job)


if __name__ == "__main__":
    main()
