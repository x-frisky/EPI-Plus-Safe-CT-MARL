"""Export the presentation to one PDF, one 1920x1080 page per slide.

    .venv/bin/python scripts/build_deck.py
    .venv/bin/python scripts/export_pdf.py          # writes export/EPI_plus_presentation.pdf

Starts the live server on a spare port (so the Live page shows the real Python demo),
renders every slide with headless Google Chrome in print mode (FAQ answers open), and
combines the screenshots into a PDF. Needs Google Chrome or Chromium installed.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
# page file -> number of slides, in presentation order
PAGES = [("index.html", 3), ("m1.html", 5), ("m2.html", 4), ("m3.html", 4), ("m4.html", 5),
         ("m5.html", 7), ("tour.html", 1), ("live.html", 1)]


def chrome() -> str:
    for c in ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser"):
        if shutil.which(c):
            return shutil.which(c)
    sys.exit("Google Chrome or Chromium is needed for the PDF export.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8020)
    ap.add_argument("--wait_ms", type=int, default=6000, help="time each slide gets to load and animate")
    a = ap.parse_args()
    out_dir = ROOT / "export"
    out_dir.mkdir(exist_ok=True)
    srv = subprocess.Popen([sys.executable, str(ROOT / "scripts" / "live_server.py"), "--port", str(a.port)],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, cwd=ROOT)
    base = f"http://127.0.0.1:{a.port}"
    try:
        for _ in range(60):
            try:
                urllib.request.urlopen(f"{base}/api/state", timeout=1)
                break
            except OSError:
                time.sleep(0.5)
        tmp = Path(tempfile.mkdtemp(prefix="epi_pdf_"))
        slides_dir = out_dir / "slides"           # kept: the report PDF reuses these images
        shutil.rmtree(slides_dir, ignore_errors=True)
        slides_dir.mkdir()
        shots = []
        for page, n in PAGES:
            for k in range(1, n + 1):
                png = slides_dir / f"{len(shots) + 1:02d}_{page.split('.')[0]}_{k}.png"
                subprocess.run([chrome(), "--headless=new", f"--user-data-dir={tmp / 'profile'}", "--hide-scrollbars",
                                "--window-size=1920,1080", "--force-device-scale-factor=1", "--enable-unsafe-swiftshader",
                                "--use-angle=swiftshader", f"--virtual-time-budget={a.wait_ms}", f"--screenshot={png}",
                                f"{base}/{page}?print#{k}"],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=120)
                if not png.exists():
                    sys.exit(f"Chrome did not render {page} slide {k}")
                shots.append(png)
                print(f"  {page} slide {k}", flush=True)
        imgs = [Image.open(p).convert("RGB") for p in shots]
        pdf = out_dir / "EPI_plus_presentation.pdf"
        imgs[0].save(pdf, "PDF", resolution=144.0, save_all=True, append_images=imgs[1:])
        print(f"wrote {pdf.relative_to(ROOT)}  ({len(imgs)} pages, {pdf.stat().st_size // 1024} KB)")
        shutil.rmtree(tmp, ignore_errors=True)
    finally:
        srv.terminate()


if __name__ == "__main__":
    main()
