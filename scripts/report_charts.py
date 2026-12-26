"""Charts for the PDF report, drawn from results/summary.json (and the pilot runs).

    .venv/bin/python scripts/report_charts.py        # writes export/report/charts/*.png
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "export" / "report" / "charts"
G = json.loads((ROOT / "results" / "summary.json").read_text())["groups"]
SCS = ["formation", "target", "corridor"]
C = {"epi": "#0891B2", "noepi": "#9CA3AF", "mappolag": "#D97706", "shield": "#6D28D9", "plus": "#A78BFA", "bad": "#E11D48"}
plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150,
                     "axes.titleweight": "bold", "axes.titlesize": 13})


def g(m, sc):
    return G.get(f"{m}|{sc}")


def bars(ax, groups, series, ylabel, pct=False):
    x = np.arange(len(groups)); w = 0.8 / len(series)
    for j, (label, color, vals, errs) in enumerate(series):
        v = np.array([np.nan if a is None else a for a in vals], float) * (100 if pct else 1)
        e = None if errs is None else np.array([0 if a is None else a for a in errs], float) * (100 if pct else 1)
        b = ax.bar(x + (j - (len(series) - 1) / 2) * w, v, w * 0.92, yerr=e, capsize=3, color=color, label=label)
        for r, val in zip(b, v):
            if not np.isnan(val):
                ax.annotate(f"{val:.0f}%" if pct else f"{val:.2f}", (r.get_x() + r.get_width() / 2, r.get_height()),
                            ha="center", va="bottom", fontsize=9, xytext=(0, 2), textcoords="offset points")
    ax.set_xticks(x, [s.capitalize() for s in groups]); ax.set_ylabel(ylabel)
    ax.legend(frameon=False, fontsize=10)


def save(fig, name):
    for ax in fig.axes:
        ax.margins(y=0.18)                       # room for the value labels above the bars
    fig.tight_layout(); fig.savefig(OUT / name, bbox_inches="tight"); plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    meth = [("EPI (with our fixes)", C["epi"], "epi"), ("EPI without epigraph", C["noepi"], "noepi"), ("MAPPO-Lagrangian", C["mappolag"], "mappolag")]

    # 1-2. reproduction: final distance and collision rate
    fig, ax = plt.subplots(figsize=(8, 4))
    bars(ax, SCS, [(n, c, [g(m, s)["final_dist"]["mean"] for s in SCS], [g(m, s)["final_dist"]["std"] for s in SCS]) for n, c, m in meth],
         "final distance to goal (lower is better)")
    ax.set_title("Who reaches the goal? (3 seeds, 100 test episodes each)"); save(fig, "repro_distance.png")
    fig, ax = plt.subplots(figsize=(8, 4))
    bars(ax, SCS, [(n, c, [g(m, s)["violation_rate"]["mean"] for s in SCS], None) for n, c, m in meth],
         "episodes with a collision (%)", pct=True)
    ax.set_title("How often do they collide?"); save(fig, "repro_collisions.png")

    # 3. learning curves on every scenario
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
    for ax, s in zip(axs, SCS):
        for n, c, m in meth:
            cv = g(m, s)["curve"]; ax.plot(cv["episode"], cv["mean_dist"], color=c, lw=2, label=n)
        ax.set_title(s.capitalize()); ax.set_xlabel("training episode")
    axs[0].set_ylabel("mean distance to goal"); axs[0].legend(frameon=False, fontsize=9)
    fig.suptitle("Learning curves: distance to goal during training (lower is better)", fontweight="bold"); save(fig, "learning_curves.png")

    # 4. paper as published vs our fixes (pilot runs on Formation)
    def pilot(run, col):
        ev = pd.read_csv(ROOT / "results" / "runs" / run / "eval.csv"); r = ev[ev.episode == 1000]
        return float((r if len(r) else ev.iloc[[-1]])[col].iloc[0])
    rows = [("As published", "pilot_epi_formation"), ("+ fix F6\n(global state)", "pilot3_epi_b0.2"), ("+ fix F7\n(time left)", "pilot5_epi_tau_b0.02")]
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
    d = [pilot(r, "mean_dist") for _, r in rows]; v = [100 * pilot(r, "violation_rate") for _, r in rows]
    cols = [C["bad"], C["noepi"], C["epi"]]
    axs[0].bar([n for n, _ in rows], d, color=cols); axs[0].set_title("Mean distance to goal"); axs[0].set_ylabel("lower is better")
    axs[1].bar([n for n, _ in rows], v, color=cols); axs[1].set_title("Episodes with a collision (%)")
    for ax, vals, fmt in ((axs[0], d, "{:.2f}"), (axs[1], v, "{:.0f}%")):
        for k, val in enumerate(vals):
            ax.annotate(fmt.format(val), (k, val), ha="center", va="bottom", xytext=(0, 2), textcoords="offset points")
    fig.suptitle("Formation after 1,000 training episodes: the paper's method vs our fixes (pilot, 1 seed)", fontweight="bold")
    save(fig, "fixes_pilot.png")

    # 5. shield effect
    st = lambda m, s, k, met="violation_rate": (g(m, s) or {}).get("stress", {}).get(k, {}).get(met, {}).get("mean")
    fig, axs = plt.subplots(1, 2, figsize=(12, 4))
    bars(axs[0], SCS, [("EPI, no shield", C["epi"], [st("epistress", s, "standard") for s in SCS], None),
                       ("EPI + our shield", C["shield"], [st("epistress", s, "shield") for s in SCS], None)], "episodes with a collision (%)", pct=True)
    axs[0].set_title("Normal episodes")
    bars(axs[1], SCS, [("EPI, no shield", C["epi"], [st("epistress", s, "spawn") for s in SCS], None),
                       ("EPI + our shield", C["shield"], [st("epistress", s, "spawn_shield") for s in SCS], None)], "episodes with a collision (%)", pct=True)
    axs[1].set_title("A tower appears mid-episode")
    fig.suptitle("Our safety shield (U3): collisions with and without it", fontweight="bold"); save(fig, "shield.png")
    fig, ax = plt.subplots(figsize=(8, 3.6))
    bars(ax, SCS, [("EPI, no shield", C["epi"], [st("epistress", s, "standard", "final_dist") for s in SCS], None),
                   ("EPI + our shield", C["shield"], [st("epistress", s, "shield", "final_dist") for s in SCS], None)], "final distance to goal")
    ax.set_title("The shield does not slow the drones down"); save(fig, "shield_distance.png")

    # 6. each upgrade alone
    ups = [("EPI", "up_epi"), ("+U1\nensemble", "up_u1"), ("+U2\ndiscrete", "up_u2"), ("+U4\ndynamic", "up_u4"), ("all four", "up_plus")]
    ups = [(n, k) for n, k in ups if g(k, "formation")]
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
    dd = [g(k, "formation")["final_dist"]["mean"] for _, k in ups]; vv = [100 * g(k, "formation")["violation_rate"]["mean"] for _, k in ups]
    cl = [C["epi"]] + [C["plus"]] * (len(ups) - 1)
    axs[0].bar([n for n, _ in ups], dd, color=cl); axs[0].set_title("Final distance to goal (lower is better)")
    axs[1].bar([n for n, _ in ups], vv, color=cl); axs[1].set_title("Episodes with a collision (%)")
    for ax, vals, fmt in ((axs[0], dd, "{:.2f}"), (axs[1], vv, "{:.0f}%")):
        for k, val in enumerate(vals):
            ax.annotate(fmt.format(val), (k, val), ha="center", va="bottom", xytext=(0, 2), textcoords="offset points")
    fig.suptitle("Each upgrade switched on alone (Formation, 10k episodes)", fontweight="bold"); save(fig, "ablation.png")

    # 7. the epigraph idea (same illustrative curves as the slide)
    x = np.linspace(-1, 1, 400); vret = 1.6 * np.abs(x - 0.85) + 0.15; vcons = 0.9 * np.exp(-((x + 0.1) ** 2) / 0.05) - 0.45; z = 1.0
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.axvspan(-0.25, 0.05, color=C["bad"], alpha=0.08, label="obstacle")
    ax.plot(x, vret - z, "--", color=C["epi"], label="future cost − z"); ax.plot(x, vcons, "--", color="#059669", label="worst future gap")
    ax.plot(x, np.maximum(vcons, vret - z), color=C["shield"], lw=3, label="epigraph value (max of the two)")
    ax.plot(x, vret + np.where((x > -0.25) & (x < 0.05), 2.2, 0) - z, color=C["bad"], lw=1.5, label="penalty value (has a cliff)")
    ax.axhline(0, color="#999", lw=0.8); ax.set_xlabel("position along the path"); ax.legend(frameon=False, fontsize=9, ncol=2)
    ax.set_title("The epigraph trick: a smooth fold instead of a cliff"); save(fig, "epigraph.png")
    print(f"charts in {OUT.relative_to(ROOT)}: {', '.join(sorted(p.name for p in OUT.glob('*.png')))}")


if __name__ == "__main__":
    main()
