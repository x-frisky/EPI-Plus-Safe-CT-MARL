"""Build the single-file presentation from presentation/src/.

    .venv/bin/python scripts/build_presentation.py

Embeds: results/summary.json (run scripts/aggregate_results.py first), every exported
policy in presentation/policies/*.json, the newest pytest report results/pytest*.xml, and
the oscillator's LQR gain (scipy). Writes
  presentation/index.html                  page body for the Artifact viewer
  presentation/EPI_plus_presentation.html  standalone file to open in any browser
"""

from __future__ import annotations

import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "presentation" / "src"
sys.path.insert(0, str(ROOT / "src"))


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


def osc_json():
    from epiplus.envs.oscillator import LQRGroundTruth
    gt = LQRGroundTruth()
    return {"K": gt.K.round(6).tolist()}


def main():
    page = (SRC / "index.html").read_text()
    summ = ROOT / "results" / "summary.json"
    results = json.loads(summ.read_text()) if summ.exists() else {"groups": {}}
    pols = {}
    for p in sorted((ROOT / "presentation" / "policies").glob("*.json")):
        d = json.loads(p.read_text())
        pols[f"{d['tag']}_{d['scenario']}"] = d
    tests = tests_json()
    rep = {
        "/*__STYLES__*/": (SRC / "styles.css").read_text(),
        "/*__SIM__*/": (SRC / "sim.js").read_text(),
        "/*__APP__*/": (SRC / "app.js").read_text(),
        "/*__RESULTS__*/": json.dumps(results, separators=(",", ":")),
        "/*__POLICIES__*/": json.dumps(pols, separators=(",", ":")),
        "/*__TESTS__*/": json.dumps(tests) if tests else "",
        "/*__OSC__*/": json.dumps(osc_json()),
    }
    for k, v in rep.items():
        page = page.replace(k, v.replace("</script", "<\\/script"))
    out = ROOT / "presentation" / "index.html"
    out.write_text(page)
    head, _, body = page.partition("</style>")
    standalone = ("<!doctype html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n"
                  "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1, viewport-fit=cover\">\n"
                  + head + "</style>\n</head>\n<body>\n" + body + "\n</body>\n</html>\n")
    (ROOT / "presentation" / "EPI_plus_presentation.html").write_text(standalone)
    print(f"built presentation: {len(page) // 1024} KB, {len(pols)} policies, "
          f"{len(results.get('groups', {}))} result groups, tests={'yes' if tests else 'no'}")


if __name__ == "__main__":
    main()
