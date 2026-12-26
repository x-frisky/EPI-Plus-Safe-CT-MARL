"""Live demo server: runs our real Python code (PyTorch policies, the CT-MPE simulator and the
CBF shield) and streams the state to a 3D drone view in the browser.

    .venv/bin/python scripts/live_server.py            # then open http://127.0.0.1:8000/live.html

Two copies of the same scenario run side by side in real time, from the same start:
  left   the trained EPI policy (the paper's method with our fixes)
  right  the same policy + our U3 safety shield, or the paper's method as published
Click the ground in the page to drop a tower into both. Uses one CPU thread for inference
(a few milliseconds per step); no training happens here.
It also serves presentation/site/, so the whole presentation works from the same address.
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import torch

from epiplus.algo.epi import EPIAgent
from epiplus.envs.ct_mpe import CTMPE
from epiplus.safety.cbf_shield import CBFShield

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "presentation" / "site"
RUNS = ROOT / "results" / "runs"
SCENARIOS = ("formation", "target", "corridor")


def load(run: str):
    d = RUNS / run
    if not (d / "model.pt").exists():
        return None
    cfg = json.loads((d / "config.json").read_text())["args"]
    agent = EPIAgent.from_state_dict(torch.load(d / "model.pt", weights_only=False))
    return {"run": run, "agent": agent, "obs_mode": cfg.get("obs_mode", "official"), "slots": cfg.get("state_slots")}


class Side:
    def __init__(self, scenario, pol, shield, label, seed):
        self.pol, self.use_shield, self.label = pol, shield, label
        self.env = CTMPE(scenario, obs_mode=pol["obs_mode"] if pol else "official",
                         state_slots=pol["slots"] if pol else None, seed=seed)
        self.m0 = len(self.env.obstacles)
        self.hits = self.fixes = 0
        self.hit = np.zeros(self.env.n, bool)
        self.shielded = np.zeros(self.env.n, bool)
        self.trails = [[p.tolist()] for p in self.env.pos]
        self.ms = 0.0

    def step(self, dt, shield):
        t0 = time.perf_counter()
        obs = self.env.observations()
        a = self.pol["agent"].act(obs, dt, explore=False)
        if self.use_shield:
            safe = shield(self.env, a)
            self.shielded = np.abs(safe - a).max(axis=1) > 1e-6
            self.fixes += int(self.shielded.sum())
            a = safe
        _, info = self.env.step(a, dt)
        self.hit = np.asarray(info.collided, bool)
        self.hits += int(self.hit.sum())
        for i, p in enumerate(self.env.pos):
            self.trails[i].append(p.tolist())
            del self.trails[i][:-90]
        self.ms = 1000 * (time.perf_counter() - t0)

    def state(self):
        e = self.env
        return {"label": self.label, "run": self.pol["run"] if self.pol else None, "shield": self.use_shield,
                "n": e.n, "t": round(e.t, 3), "pos": e.pos.round(4).tolist(), "vel": e.vel.round(4).tolist(),
                "radii": e.radii.tolist(), "obstacles": e.obstacles.round(4).tolist(), "obsR": e.obstacle_radii.tolist(),
                "m0": self.m0, "goals": e.goals().round(4).tolist(), "hit": self.hit.tolist(), "shielded": self.shielded.tolist(),
                "hits": self.hits, "fixes": self.fixes, "trails": self.trails, "ms": round(self.ms, 2)}


class Live:
    def __init__(self):
        torch.set_num_threads(1)
        self.pols = {sc: load(f"epi_{sc}_s113") for sc in SCENARIOS}
        self.paper = load("pilot_epi_formation")          # the paper's method as published (pilot run)
        self.shield = CBFShield()
        self.lock = threading.Lock()
        self.scenario, self.right, self.dt, self.playing, self.seed = "formation", "shield", 0.1, True, 3
        self.log = []
        self.reset()

    def note(self, msg):
        self.log.append(f"{time.strftime('%H:%M:%S')}  {msg}")
        del self.log[:-12]

    def reset(self):
        sc, pol = self.scenario, self.pols[self.scenario]
        self.L = Side(sc, pol, False, "EPI with our fixes", self.seed)
        if self.right == "paper" and self.paper and sc == "formation":
            self.R = Side(sc, self.paper, False, "Paper's method as published", self.seed)
        else:
            self.R = Side(sc, pol, True, "EPI + our shield (final)", self.seed)
        self.note(f"reset {sc}: left {self.L.pol['run']}, right {self.R.label}")

    def tick(self):
        with self.lock:
            if not self.playing:
                return
            for s in (self.L, self.R):
                s.step(self.dt, self.shield)
            if self.L.hit.any() and not getattr(self, "_hl", False):
                self.note(f"left: collision at t = {self.L.env.t:.1f} s")
            self._hl = bool(self.L.hit.any())
            if self.R.shielded.any() and not getattr(self, "_sr", False):
                self.note(f"right: shield corrected agent(s) {np.flatnonzero(self.R.shielded).tolist()} at t = {self.R.env.t:.1f} s")
            self._sr = bool(self.R.shielded.any())
            if self.L.env.t > 9.5:
                self.seed += 1
                self.reset()

    def run(self):
        nxt = time.perf_counter()
        while True:
            self.tick()
            nxt += self.dt
            time.sleep(max(0.0, nxt - time.perf_counter()))
            nxt = max(nxt, time.perf_counter() - 0.5)

    def command(self, c):
        with self.lock:
            a = c.get("action")
            if a == "drop":
                p, r = [float(c["x"]), float(c["y"])], float(c.get("r", 0.07))
                if min(np.linalg.norm(self.L.env.pos - p, axis=1)) > 0.12:
                    for s in (self.L, self.R):
                        s.env.add_obstacle(p, r)
                    self.note(f"tower dropped at ({p[0]:+.2f}, {p[1]:+.2f})")
            elif a == "reset":
                self.reset()
            elif a == "scenario" and c.get("value") in SCENARIOS and self.pols.get(c["value"]):
                self.scenario = c["value"]
                self.reset()
            elif a == "right" and c.get("value") in ("shield", "paper"):
                self.right = c["value"]
                self.reset()
            elif a == "dt":
                self.dt = float(np.clip(float(c["value"]), 0.02, 0.25))
                self.note(f"decision interval set to {self.dt:.2f} s")
            elif a == "play":
                self.playing = bool(c["value"])

    def snapshot(self):
        with self.lock:
            return {"scenario": self.scenario, "right": self.right, "dt": self.dt, "playing": self.playing,
                    "torch": torch.__version__, "L": self.L.state(), "R": self.R.state(), "log": self.log,
                    "paper_available": self.paper is not None,
                    "scenarios": [s for s in SCENARIOS if self.pols.get(s)]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1")
    args = ap.parse_args()
    live = Live()
    threading.Thread(target=live.run, daemon=True).start()

    class H(SimpleHTTPRequestHandler):
        def __init__(self, *a, **k):
            super().__init__(*a, directory=str(SITE), **k)

        def log_message(self, *a):
            pass

        def end_headers(self):
            # always serve the latest build: without this the browser keeps stale pages after a rebuild
            self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
            super().end_headers()

        def _json(self, obj):
            b = json.dumps(obj).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            if self.path.startswith("/api/state"):
                return self._json(live.snapshot())
            return super().do_GET()

        def do_POST(self):
            if self.path.startswith("/api/cmd"):
                n = int(self.headers.get("Content-Length", 0))
                live.command(json.loads(self.rfile.read(n) or b"{}"))
                return self._json({"ok": True})
            self.send_error(404)

    srv = ThreadingHTTPServer((args.host, args.port), H)
    print(f"Live demo: http://{args.host}:{args.port}/live.html   (presentation: http://{args.host}:{args.port}/index.html)")
    print("Running the real PyTorch policies and CBF shield. Ctrl+C to stop.")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
