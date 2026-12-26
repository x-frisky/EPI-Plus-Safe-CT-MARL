"""Package the presentation for sharing.

    .venv/bin/python scripts/build_deck.py      # first, so the site is current
    .venv/bin/python scripts/export_share.py

Writes export/:
  EPI_plus_presentation.zip   the presentation only: unzip, open index.html (no install needed;
                              the 3D views and charts load their libraries from the internet)
  EPI_plus_live_demo.zip      presentation + live server + our code + the trained models;
                              unzip and run start_live_demo.sh (Linux/macOS) or
                              start_live_demo.bat (Windows). Needs Python 3.10+.
"""

from __future__ import annotations

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "export"
SITE = ROOT / "presentation" / "site"
MODELS = ["epi_formation_s113", "epi_target_s113", "epi_corridor_s113", "pilot_epi_formation"]

README_STATIC = """EPI+ : Safe continuous-time multi-agent RL (course project)
=============================================================

Open index.html in Chrome, Edge or Firefox.

  Arrow keys   next / previous slide (and next presenter's page)
  N            presenter notes
  T            light / dark theme
  "Auto demo"  in the top bar: a 90-second demo with subtitles (press Play)

Needs an internet connection the first time, for the 3D views and charts.
The "Live" page needs the live-demo package (it runs our Python code).
Code: https://github.com/x-frisky/EPI-Plus-Safe-CT-MARL
"""

README_LIVE = """EPI+ live demo: our real Python code driving 3D drones
=========================================================

Needs Python 3.10 or newer (python.org). The first start installs PyTorch (CPU,
about 200 MB) into a local folder called .venv; later starts are instant.

  Linux / macOS:  open a terminal in this folder and run   sh start_live_demo.sh
  Windows:        double-click start_live_demo.bat

Then open http://127.0.0.1:8000/live.html in your browser
(the whole presentation is at http://127.0.0.1:8000/index.html).
Stop the server with Ctrl+C.

What runs: scripts/live_server.py loads the trained PyTorch models in results/runs/,
steps our continuous-time simulator and CBF safety shield in real time, and streams the
drones to the page. Click the ground to drop a tower into both arenas.
"""

START_SH = """#!/bin/sh
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
  python3 -m venv .venv || exit 1
  .venv/bin/pip install --quiet torch --index-url https://download.pytorch.org/whl/cpu || exit 1
  .venv/bin/pip install --quiet numpy scipy || exit 1
fi
PYTHONPATH=src .venv/bin/python scripts/live_server.py
"""

START_BAT = """@echo off
cd /d "%~dp0"
if not exist .venv\\Scripts\\python.exe (
  python -m venv .venv || exit /b 1
  .venv\\Scripts\\pip install --quiet torch --index-url https://download.pytorch.org/whl/cpu || exit /b 1
  .venv\\Scripts\\pip install --quiet numpy scipy || exit /b 1
)
set PYTHONPATH=src
.venv\\Scripts\\python scripts\\live_server.py
pause
"""


def add_tree(z: zipfile.ZipFile, src: Path, arc: str, skip=("_artifact_index.html",)):
    for p in sorted(src.rglob("*")):
        if p.is_file() and p.name not in skip and "__pycache__" not in p.parts:
            z.write(p, f"{arc}/{p.relative_to(src).as_posix()}")


def main():
    OUT.mkdir(exist_ok=True)
    a = OUT / "EPI_plus_presentation.zip"
    with zipfile.ZipFile(a, "w", zipfile.ZIP_DEFLATED) as z:
        add_tree(z, SITE, "EPI_plus_presentation")
        z.writestr("EPI_plus_presentation/README.txt", README_STATIC)
        for pdf in ("EPI_plus_presentation.pdf", "EPI_plus_project_report.pdf"):   # if exported
            if (OUT / pdf).exists():
                z.write(OUT / pdf, f"EPI_plus_presentation/{pdf}")
    b = OUT / "EPI_plus_live_demo.zip"
    top = "EPI_plus_live_demo"
    with zipfile.ZipFile(b, "w", zipfile.ZIP_DEFLATED) as z:
        add_tree(z, SITE, f"{top}/presentation/site")
        add_tree(z, ROOT / "src" / "epiplus", f"{top}/src/epiplus")
        z.write(ROOT / "scripts" / "live_server.py", f"{top}/scripts/live_server.py")
        for run in MODELS:
            for f in ("model.pt", "config.json"):
                z.write(ROOT / "results" / "runs" / run / f, f"{top}/results/runs/{run}/{f}")
        z.write(ROOT / "docs" / "PROJECT_REPORT.md", f"{top}/PROJECT_REPORT.md")
        if (OUT / "EPI_plus_project_report.pdf").exists():
            z.write(OUT / "EPI_plus_project_report.pdf", f"{top}/EPI_plus_project_report.pdf")
        z.writestr(f"{top}/README.txt", README_LIVE)
        z.writestr(zipfile.ZipInfo(f"{top}/start_live_demo.sh"), START_SH)
        z.writestr(f"{top}/start_live_demo.bat", START_BAT.replace("\n", "\r\n"))
    for p in (a, b):
        print(f"wrote {p.relative_to(ROOT)}  ({p.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
