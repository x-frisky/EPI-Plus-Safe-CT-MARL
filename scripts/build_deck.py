"""Build the multi-page presentation (one page per member) from presentation/source/.

    .venv/bin/python scripts/aggregate_results.py      # first, after new results
    .venv/bin/python scripts/build_deck.py

Writes presentation/site/:
  index.html, m1.html ... m5.html     the hub and one page per member (open index.html in a browser)
  assets/                             theme, deck engine, widgets, simulator, results, policies
  _artifact_index.html                the hub without <!doctype>, for the published Artifact
"""

from __future__ import annotations

import json
import shutil
import time
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DECK = ROOT / "presentation" / "source"
OUT = ROOT / "presentation" / "site"
sys.path.insert(0, str(ROOT / "src"))

CHART = "https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.1/chart.umd.min.js"
THREE = "https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"
FONTS = ("https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700"
         "&family=JetBrains+Mono:wght@400;600&family=Space+Grotesk:wght@500;600;700&display=swap")

# page id -> (file, title, libraries, policies to load)
PAGES = {
    "home": ("index.html", "EPI+ Safe Multi-Agent RL", [THREE], ["epiplus_formation"]),
    "m1": ("m1.html", "EPI+ · Problem and theory", [THREE], []),
    "m2": ("m2.html", "EPI+ · Algorithm and audit", [], []),
    "m3": ("m3.html", "EPI+ · Environments", [CHART, THREE], ["epi_formation", "epi_target", "epi_corridor"]),
    "m4": ("m4.html", "EPI+ · Tests and reproduction", [CHART], []),
    "m5": ("m5.html", "EPI+ · EPI+ and live demo", [CHART, THREE], ["epi_formation", "epi_target", "epi_corridor",
                                                              "epiplus_formation", "epiplus_target", "epiplus_corridor"]),
    "tour": ("tour.html", "EPI+ · Automated demo", [THREE], ["epi_formation", "paper_formation"]),
    "live": ("live.html", "EPI+ · Live server", [THREE], []),
}


def tests_json():
    xs = sorted((ROOT / "results").glob("pytest*.xml"), key=lambda p: p.stat().st_mtime)
    if not xs:
        return None
    root = ET.parse(xs[-1]).getroot()
    suite = root if root.tag == "testsuite" else root.find("testsuite")
    cases = []
    for tc in suite.iter("testcase"):
        failed = tc.find("failure") is not None or tc.find("error") is not None
        cls = tc.get("classname", "")
        cases.append({"file": cls.replace(".", "/") + ".py" if cls else "", "name": tc.get("name"),
                      "time": round(float(tc.get("time", 0)), 2), "status": "fail" if failed else "pass"})
    return {"cases": cases, "time": round(float(suite.get("time", 0)), 1),
            "source": f"pytest report from a Kaggle training job ({xs[-1].name})"}


def main():
    from epiplus.envs.oscillator import LQRGroundTruth
    assets = OUT / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    for f in ("theme.css", "deck.js", "drones3d.js", "widgets.js"):
        shutil.copy(DECK / f, assets / f)
    shutil.copy(DECK / "sim.js", assets / "sim.js")
    summ = ROOT / "results" / "summary.json"
    data = {"results": json.loads(summ.read_text()) if summ.exists() else {"groups": {}},
            "tests": tests_json(), "osc": {"K": LQRGroundTruth().K.round(6).tolist()}}
    (assets / "data.js").write_text("window.EPI_DATA=" + json.dumps(data, separators=(",", ":")) + ";\n")
    pols = {}
    for p in sorted((DECK / "policies").glob("*.json")):
        d = json.loads(p.read_text())
        key = f"{d['tag']}_{d['scenario']}"
        (assets / f"pol_{key}.js").write_text(
            "(window.EPI_POLICIES=window.EPI_POLICIES||{})[" + json.dumps(key) + "]="
            + json.dumps(d, separators=(",", ":")) + ";\n")
        pols[key] = True

    ver = str(int(time.time()))          # cache-buster: every rebuild makes browsers fetch fresh assets
    for pid, (fname, title, libs, need) in PAGES.items():
        body = (DECK / "pages" / f"{pid}.html").read_text()
        head = (f'<meta charset="utf-8">\n<meta name="viewport" content="width=device-width, initial-scale=1">\n'
                f"<title>{title}</title>\n"
                f'<link rel="preconnect" href="https://fonts.googleapis.com">\n<link rel="stylesheet" href="{FONTS}">\n'
                f'<link rel="stylesheet" href="assets/theme.css">\n')
        scripts = "".join(f'<script src="{u}"></script>\n' for u in libs)
        scripts += '<script src="assets/sim.js"></script>\n<script src="assets/data.js"></script>\n'
        scripts += "".join(f'<script src="assets/pol_{k}.js"></script>\n' for k in need if k in pols)
        scripts += '<script src="assets/deck.js"></script>\n'
        if THREE in libs:
            scripts += '<script src="assets/drones3d.js"></script>\n'
        scripts += '<script src="assets/widgets.js"></script>\n'
        head = head.replace('.css"', f'.css?v={ver}"')
        scripts = scripts.replace('.js"></script>', f'.js?v={ver}"></script>').replace(f'.min.js?v={ver}"', '.min.js"')
        main_html = f'<div id="stage" data-page="{pid}">\n{body}\n</div>\n{scripts}'
        (OUT / fname).write_text(f'<!doctype html>\n<html lang="en">\n<head>\n{head}</head>\n<body>\n{main_html}</body>\n</html>\n')
        if pid == "home":
            (OUT / "_artifact_index.html").write_text(head + main_html)
    size = sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file()) // 1024
    print(f"built presentation/site: {len(PAGES)} pages, {len(pols)} policies, "
          f"{len(data['results'].get('groups', {}))} result groups, tests={'yes' if data['tests'] else 'no'}, {size} KB")


if __name__ == "__main__":
    main()
