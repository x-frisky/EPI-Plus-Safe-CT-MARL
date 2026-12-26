"""Build the detailed, easy-language project report as a PDF.

    .venv/bin/python scripts/export_pdf.py        # slide pictures (export/slides/) + slide PDF
    .venv/bin/python scripts/report_charts.py     # charts (export/report/charts/)
    .venv/bin/python scripts/make_report_pdf.py   # writes export/EPI_plus_project_report.pdf

The report explains the project in plain words: the problem, every RL model, the technology,
what we found and improved, all results with charts, and every slide with a picture and a
detailed explanation. Rendered with headless Google Chrome.
"""

from __future__ import annotations

import html
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "export"
REP = EXP / "report"
G = json.loads((ROOT / "results" / "summary.json").read_text())["groups"]


def pct(v):
    return f"{100 * v:.0f}%"


def gv(m, sc, k="final_dist", st=None):
    g = G[f"{m}|{sc}"]
    return (g["stress"][st][k] if st else g[k])["mean"]


# ------------------------------------------------------------------ slide guide
# (file, title, what you see, what it means, what to do / say)
SLIDES = [
    ("01_index_1", "Cover", "The project title, the base paper, and a 3D view of three drones flying in formation around two towers.",
     "The drones are not a video. They are our trained neural network (the EPI+ policy) making decisions live in the browser, 10 times per second. Each drone sees only its own sensors and decides on its own.",
     "Open with one sentence: we took a 2026 research paper on safe robot teams, rebuilt it, found what was wrong, and made it safer. Drag the 3D view to rotate it."),
    ("02_index_2", "Outline", "Six cards: one per presenter, plus a card saying every part ends with questions and answers.",
     "The presentation is split into five parts so each team member presents one topic: the problem, the algorithm, the environment, the tests, and our improvements.",
     "Click a card to jump to that presenter's page."),
    ("03_index_3", "Results at a glance", "Three big numbers: how much closer to the goal our EPI gets than the paper's baseline, the 7 problems we found, and how much our shield cuts collisions.",
     "These numbers are read live from our real training results. The note underneath is our honest summary: two of our ideas worked (the fixes and the shield), two did not (U1 and U2).",
     "Read the three numbers, then the honest note. Examiners trust a project more when it reports what did not work."),
    ("04_m1_1", "The problem", "Three cards: continuous time, hard safety, many agents. Below them, the paper's main equation.",
     "Robots act at uneven moments (continuous time). They must never collide (hard safety). There are several of them, each deciding alone (many agents). The equation says: make the total cost as small as possible, but keep the collision measure at or below zero at every moment.",
     "Explain each card in one sentence. Point at the equation: 'minimize cost, subject to safety at all times'."),
    ("05_m1_2", "The base paper", "The paper's idea (add a budget z), its key formula, what it reports, and the weaknesses it admits in its own appendix.",
     "Instead of one value with a big penalty for collisions, the paper learns two smooth values and combines them. The right column lists the weaknesses the paper itself admits; our upgrades target exactly those.",
     "Say that we did not pick easy targets: the weaknesses come from the paper's own appendix."),
    ("06_m1_3", "The epigraph trick (interactive)", "A plot with four curves and a shaded red band for an obstacle, a slider for z, and a checkbox for the penalty version.",
     "Cyan is the future cost minus z, green is the worst future gap to an obstacle, and violet is the larger of the two: the epigraph value. It is smooth. The red curve (penalty version) jumps up like a cliff at the obstacle, and a neural network cannot learn a cliff well, so its slope there is wrong and the robot is misled.",
     "Drag the z slider: the violet curve switches between following the goal and protecting safety. Tick the penalty box to show the cliff."),
    ("07_m1_4", "Value landscape in 3D", "A rotating 3D surface over the Formation arena, with buttons for the epigraph and penalty versions.",
     "Height is how 'expensive' each spot is for one drone. The epigraph surface rises smoothly near obstacles, so following its slope steers the drone around them. The penalty surface has walls. This is an illustration built from the real layout, not a trained network.",
     "Drag to rotate, scroll to zoom, switch between the two surfaces."),
    ("08_m1_5", "FAQ: problem and theory", "Four questions with their answers.",
     "Why not just use a big penalty? Why continuous time? What does the budget z mean? Is it guaranteed safe? (No, which is what our shield addresses.)",
     "In the live deck the answers open on click; in this PDF they are all shown."),
    ("09_m2_1", "Training pipeline (interactive)", "A diagram with five blocks: Rollout, Outer step, Models, Critic, Actor, and a panel explaining the selected block.",
     "One training round: the drones fly one episode (Rollout); for each moment we compute the safe budget z* (Outer step); we learn how the world moves (Models); we train the two value networks (Critic); and we improve the drones' policy (Actor). Then the next episode starts with the better policy.",
     "Click each block from left to right while explaining it."),
    ("10_m2_2", "Losses and networks", "The formulas for the three critic losses, the budget z*, and the actor loss, and a table of all networks.",
     "The critic learns from three signals: the physics equation (HJB residual), the real outcome of the episode (target), and the correct slope of the value (value-gradient iteration). The actor uses that slope to improve. The table lists every network, what it sees and its size.",
     "One sentence per loss. Stress that the slope (gradient) matters most, because the actor follows it."),
    ("11_m2_3", "Seven findings", "F1 to F7: problems we found by comparing the paper with the authors' code.",
     "F6 and F7 are the most important: without fixing them, the paper's method did not learn at all in our setup. F1 shows the paper's 'ground truth' safety filter never actually acted. Every finding is backed by a test or a measurement.",
     "This answers 'what did you learn by rebuilding it?'."),
    ("12_m2_4", "FAQ: algorithm", "Four questions with answers.", "Did we use the authors' code? (No, we wrote our own.) Why a learned model? How do we know the findings are real? What is value-gradient iteration?", "—"),
    ("13_m3_1", "Live environment (interactive)", "A 3D arena with drones, towers and green landing pads, plus controls and a table of the environment's rules.",
     "This is the trained EPI policy flying the chosen task live. Clicking the ground drops a new red tower. The base policy was trained on fixed layouts, so it cannot see new towers and often flies into them: this is the weakness our upgrades address.",
     "Drop a tower in front of a drone; switch scenarios; change the decision interval Δt."),
    ("14_m3_2", "Irregular time", "A bar chart: how many decisions in one episode fall into each time-interval bin.",
     "Each 5-second episode is cut into 50 decisions at random moments: some come after 0.01 s, others after 0.3 s. The networks take the interval as an input, so one policy works at any rhythm. There is no dataset: the simulator creates all training data.",
     "Press 'Resample episode' a few times."),
    ("15_m3_3", "Oscillator test (finding F1)", "A line chart of the gap between two masses over time, with a red line (paper's safety filter), a green line (ours) and a dashed limit.",
     "This system has an exact known answer, so it can expose bugs. The paper's safety filter cannot act, because it watches positions but the control changes accelerations. The red line crosses the safety limit; our second-order filter (green) stays below it. Over 200 random starts: 4 violations for the paper's version, 0 for ours.",
     "Set v₁ high and v₂ negative to make the red line cross the limit."),
    ("16_m3_4", "FAQ: environment", "Four questions with answers.", "Why not MuJoCo robots? Is the demo really the trained network? Why does the drone ignore a dropped tower? Where does the data come from?", "—"),
    ("17_m4_1", "Test suite", "The real list of 63 automated tests from a Kaggle training job, a filter box, and a table of what the tests prove.",
     "Every training job on Kaggle first ran all tests and would have stopped if any failed. Tests compare our code against exact known answers (formulas, physics, safety properties).",
     "Type 'shield' in the filter to show the safety tests."),
    ("18_m4_2", "Live code (interactive)", "The shield's core function as editable code, buttons to run its tests, insert a bug and reset, and the test results.",
     "Shows that our tests really catch mistakes: 'Insert a bug' flips one sign, and a test immediately fails; 'Reset code' makes all four pass again.",
     "Insert a bug → Run tests (one fails) → Reset code (all pass)."),
    ("19_m4_3", "Reproduction: learning curves", "A line chart of distance to goal during 30,000 training episodes for three methods, and cards with their final numbers.",
     "Lower is better. EPI (cyan) gets close to the goal; MAPPO-Lagrangian (orange), the paper's main competitor, stays far away. EPI without the epigraph form (grey) is in between. This matches the paper's ranking.",
     "Switch scenario and curve type (distance, collisions, reward)."),
    ("20_m4_4", "Reproduction summary", "A table of final distance, collision rate and reward for all 9 method/scenario combinations; the best distance per scenario in violet.",
     "The paper's ranking holds. But EPI still collides in about 40% of Target episodes. MAPPO-Lagrangian's 0% there is not a win: it never gets near the goal.",
     "Read the caveat aloud: it sets up the shield in part 5."),
    ("21_m4_5", "FAQ: tests and reproduction", "Four questions with answers.", "Why do our numbers differ from the paper's? Why 3 seeds? What does a test check? Why CPUs and not a GPU?", "—"),
    ("22_m5_1", "Our contribution", "Three cards: our fixes (90% → 0% collisions), our shield (Target collisions cut by more than half), and the two upgrades we rejected.",
     "The core message: the paper's method as published did not learn in our setup; our fixes made it learn; our shield then made it safer where it was still unsafe. The final method is EPI + our fixes + the shield.",
     "Lead with this slide in part 5."),
    ("23_m5_2", "The four upgrades", "Four cards, U1 to U4, each with the weakness it targets and how it works.",
     "U1: five world models instead of one, to be careful under noise. U2: a more exact critic equation for large time steps. U3: a safety shield that corrects unsafe actions at run time. U4: letting the policy see obstacles that appear mid-episode. Each can be switched on or off.",
     "Say which worked: U3 clearly; U4 only together with the shield; U1 and U2 did not."),
    ("24_m5_3", "Stress tests (interactive)", "A bar chart comparing EPI (cyan) and the four-upgrade EPI+ (violet) per scenario under the chosen test, and a card explaining it.",
     "Tests: shield on/off, a tower appearing mid-episode, noise, and fixed time steps. The shield test is the clear win. Under heavy noise, both versions fail, so U1 did not solve noise.",
     "Step through the four tests with the dropdown."),
    ("25_m5_4", "Each upgrade alone", "A table of each upgrade switched on alone (red = worse than EPI) and three cards: worked, did not work, mixed.",
     "Measured honestly: U1 raised collisions, U2 made the drones end farther from the goal, U4 alone collided more. That is why the final method uses only the fixes plus the shield.",
     "Point at the red numbers and explain why negative results are still results."),
    ("26_m5_5", "Live sandbox (interactive)", "Two 3D arenas from the same start: EPI on the left, EPI + our shield on the right, with controls.",
     "Click either arena to drop a tower into both at the same spot. The left drones cannot see it and often hit it (red glow); the right side's shield steers around it (green bubble = shield correction). The counters show collisions and corrections.",
     "Drop towers, then raise Δt and noise."),
    ("27_m5_6", "Conclusion", "A table comparing EPI, EPI + shield (our final method) and all four upgrades, normally and with a dropped tower, and three summary cards.",
     "With our shield, collisions on Target fall from about 40% to 17% and on Corridor from 13% to 7%, while the distance to the goal stays the same. Limits: 2-D tasks only, the shield assumes known shapes and dynamics, U1/U2 need more work.",
     "Read the Target row, then the three cards, then invite questions."),
    ("28_m5_7", "FAQ: EPI+", "Five questions with answers.", "Is the shield a guarantee? Is the paper's method better than ours? Why present U1 and U2? Why does the four-upgrade version end farther away? What next?", "—"),
    ("29_tour_1", "Automated demo", "A self-running 90-second demo with two 3D views, a progress bar of seven scenes and subtitles at the bottom.",
     "Seven scenes tell the whole story with the real networks: the task, irregular time, the paper's method vs our fix, a tower dropped with and without the shield, the measured results, what did not work, and the final method. 'Voice: on' reads the subtitles aloud.",
     "Use it as a backup if a live demo fails, or let it run at the start."),
    ("30_live_1", "Live server", "Two 3D arenas streamed from our Python program, with controls, step times and a server log.",
     "This page shows our real Python code running: the server loads the trained PyTorch models and runs our simulator and safety shield in real time, then sends the drone positions to the page. The log shows events such as 'shield corrected agent 1'.",
     "Start the server before presenting: .venv/bin/python scripts/live_server.py, then open http://127.0.0.1:8000/live.html."),
]


def table(rows, head):
    th = "".join(f"<th>{h}</th>" for h in head)
    tr = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f"<table><thead><tr>{th}</tr></thead><tbody>{tr}</tbody></table>"


def build_html() -> str:
    sc = ["formation", "target", "corridor"]
    repro = [[s.capitalize(), name, f"{gv(m, s):.3f}", pct(gv(m, s, 'violation_rate'))]
             for s in sc for m, name in (("epi", "EPI (with our fixes)"), ("noepi", "EPI without epigraph"), ("mappolag", "MAPPO-Lagrangian"))]
    shield = [[s.capitalize(), pct(gv("epistress", s, "violation_rate", "standard")), pct(gv("epistress", s, "violation_rate", "shield")),
               pct(gv("epistress", s, "violation_rate", "spawn")), pct(gv("epistress", s, "violation_rate", "spawn_shield")),
               f"{gv('epistress', s, 'final_dist', 'standard'):.3f} → {gv('epistress', s, 'final_dist', 'shield'):.3f}"] for s in sc]
    slides_html = "".join(f"""
      <section class="slide-page">
        <h3>Slide {i + 1}: {html.escape(t)}</h3>
        <img src="../slides/{f}.png" alt="Slide {i + 1}">
        <p><b>What you see.</b> {html.escape(see)}</p>
        <p><b>What it means.</b> {html.escape(mean)}</p>
        {f'<p><b>What to do or say.</b> {html.escape(do)}</p>' if do != '—' else ''}
      </section>""" for i, (f, t, see, mean, do) in enumerate(SLIDES))
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>EPI+ project report</title>
<style>
@page {{ size: A4; margin: 16mm 15mm 18mm; }}
body {{ font: 11pt/1.55 "Inter", "Segoe UI", Arial, sans-serif; color: #141733; }}
h1 {{ font-size: 30pt; line-height: 1.1; margin: 0 0 8px; color: #141733; }}
h2 {{ font-size: 17pt; color: #6D28D9; margin: 26px 0 8px; border-bottom: 2px solid #EDE7FE; padding-bottom: 4px; page-break-after: avoid; }}
h3 {{ font-size: 13pt; margin: 16px 0 6px; page-break-after: avoid; }}
p {{ margin: 6px 0; }} ul {{ margin: 6px 0 6px 20px; padding: 0; }} li {{ margin: 3px 0; }}
table {{ width: 100%; border-collapse: collapse; margin: 10px 0; font-size: 9.5pt; page-break-inside: avoid; }}
th {{ background: #EDE7FE; text-align: left; padding: 6px 8px; }} td {{ border-bottom: 1px solid #E4E6F1; padding: 5px 8px; vertical-align: top; }}
img {{ width: 100%; border: 1px solid #E4E6F1; border-radius: 6px; }}
figure {{ margin: 12px 0; page-break-inside: avoid; }} figcaption {{ font-size: 9.5pt; color: #545B7A; margin-top: 4px; }}
.box {{ background: #F6F2FF; border-left: 5px solid #6D28D9; padding: 10px 14px; border-radius: 6px; margin: 10px 0; page-break-inside: avoid; }}
.box.ok {{ background: #ECFDF5; border-color: #059669; }} .box.bad {{ background: #FFF1F2; border-color: #E11D48; }}
.cover {{ height: 245mm; display: flex; flex-direction: column; justify-content: center; page-break-after: always; }}
.cover .eyebrow {{ color: #6D28D9; font-weight: 700; letter-spacing: 2px; text-transform: uppercase; font-size: 10pt; }}
.cover .sub {{ font-size: 13pt; color: #545B7A; margin-top: 10px; }}
.toc li {{ margin: 2px 0; }}
.break {{ page-break-before: always; }}
.slide-page {{ page-break-inside: avoid; margin-bottom: 18px; }}
.slide-page img {{ margin-bottom: 4px; }}
.model {{ border: 1px solid #E4E6F1; border-radius: 8px; padding: 8px 12px; margin: 8px 0; page-break-inside: avoid; }}
.model b.n {{ color: #6D28D9; }}
code {{ font-family: "JetBrains Mono", Consolas, monospace; font-size: 9.5pt; background: #F3F4F8; padding: 1px 4px; border-radius: 3px; }}
</style></head><body>

<div class="cover">
  <div class="eyebrow">Reinforcement Learning · Course project report</div>
  <h1>EPI+: making a team of robots learn to be safe</h1>
  <div class="sub">We rebuilt a 2026 research method for safe multi-robot control, found what was wrong with it, and made it safer — explained in plain words, with every result and every slide.</div>
  <img src="../slides/01_index_1.png" style="margin-top:18px">
  <p style="margin-top:14px;color:#545B7A">Base paper: X. Wang, L. Zhang, H. Pu, H. Li, A. H. Qureshi. <i>Safe Continuous-time Multi-Agent Reinforcement Learning via Epigraph Form.</i> ICLR 2026, Purdue University.<br>
  Code: github.com/x-frisky/EPI-Plus-Safe-CT-MARL</p>
</div>

<h2>Contents</h2>
<ol class="toc">
<li>The whole project in two minutes</li><li>Key words, explained simply</li><li>The problem we work on</li><li>How the paper's method works</li>
<li>Every RL model we used</li><li>The environment and the data</li><li>What we found wrong in the paper (F1–F7)</li><li>What we improved (fixes and upgrades U1–U4)</li>
<li>Results, with charts</li><li>The technology we used</li><li>How we trained and tested</li><li>How to run it yourself</li><li>Limits and next steps</li>
<li>Every slide, one by one, explained</li></ol>

<h2>1. The whole project in two minutes</h2>
<p>Imagine three delivery drones that must each fly to a landing pad, without crashing into towers or into each other. Nobody programs their moves by hand: each drone has a small neural network that <b>learns by trial and error</b> — this is <b>reinforcement learning (RL)</b>. Every crash costs a lot, every second far from the goal costs a little, and the network slowly learns moves that keep the total cost low.</p>
<p>Three things make this hard: the drones act at <b>uneven moments in time</b>, they must <b>never crash</b>, and there are <b>several of them</b>, each deciding alone. A 2026 paper called <b>EPI</b> proposed a clever way to handle all three. We:</p>
<ul>
<li><b>Rebuilt EPI from scratch</b> in Python and PyTorch, with the paper's test tasks and its competitor methods.</li>
<li><b>Compared it line by line with the authors' code</b> and found 7 problems. Two of them (F6, F7) stopped the method from learning at all; we fixed them.</li>
<li><b>Tried four upgrades</b> (U1–U4). The <b>safety shield (U3)</b> clearly worked; two others did not, and we report that honestly.</li>
<li><b>Trained about 50 versions</b> on free Kaggle computers and tested each on 100 unseen episodes.</li>
<li>Built an <b>interactive presentation</b> with live 3D drones, an automated demo, and a live server that runs our real Python code.</li>
</ul>
<div class="box ok"><b>The result in one line.</b> The paper's method as published crashed in 90% of test episodes in our setup; with our fixes it reached 0% at the same training time, and our safety shield then cut crashes on the hardest task from 40% to 17% without slowing the drones down.</div>

<h2>2. Key words, explained simply</h2>
{table([
    ["Reinforcement learning (RL)", "Learning by trial and error: an agent tries actions, gets a cost or reward, and improves its choices over many attempts."],
    ["Agent", "One decision-maker; here, one drone."],
    ["Multi-agent RL", "Several agents learn at the same time and must cooperate."],
    ["Policy", "The agent's 'brain': a neural network that turns what it senses into an action (here, an acceleration)."],
    ["Critic / value function", "A second network that predicts how good or bad the future looks from a situation. The policy improves by following its advice."],
    ["Episode", "One attempt from start to end: here, 5 seconds with 50 decisions."],
    ["Continuous time", "Decisions do not come on a fixed clock; the time between them (Δt) changes."],
    ["Constraint", "A rule that must never be broken: here, 'never overlap a tower or another drone'."],
    ["Epigraph form", "The paper's trick: instead of one value with a huge crash penalty (which has a cliff), use two smooth values and take the larger one."],
    ["HJB equation", "Hamilton–Jacobi–Bellman: the physics-style equation that a correct value function must satisfy in continuous time."],
    ["Safety shield / CBF", "A small mathematical filter (control barrier function) that checks each action and corrects it if it would lead to a crash."],
    ["Seed", "One independent training run with different random numbers. We use 3 seeds to make sure a result is not luck."],
    ["Violation rate", "The share of test episodes with at least one crash. Lower is better."],
], ["Word", "Meaning"])}

<h2>3. The problem we work on</h2>
<p>A team of 2–3 drones moves in a square arena. Each drone controls its acceleration in two directions. It must reach its own landing pad (or, in some tasks, a formation together with the others) while never touching a tower or another drone. Each drone only sees its own sensors: its speed, its position, where its goal is, and where the nearby towers and teammates are. Decisions come at irregular moments: sometimes 0.01 s apart, sometimes 0.3 s.</p>
<p>The goal written as math (paper Eq. 2): make the total cost (distance to the goal over time) as small as possible, <i>subject to</i> the crash measure staying at or below zero at every moment.</p>

<h2>4. How the paper's method works</h2>
<p><b>The trouble with penalties.</b> The usual trick is to add a huge penalty for crashing. But then the value function (how bad the future looks) jumps up like a cliff at the edge of every obstacle. A neural network cannot learn a cliff well, so near obstacles its advice is wrong, exactly where it matters most.</p>
<p><b>The epigraph trick.</b> EPI learns two smooth values instead: the <b>future cost</b> and the <b>worst future gap</b> to an obstacle. It combines them with a budget number <i>z</i>, taking the larger of "future cost minus z" and "worst gap". The result is smooth everywhere, and searching for the smallest safe z recovers the original answer.</p>
<figure><img src="charts/epigraph.png"><figcaption>Figure 1. The epigraph trick on a 1-D example. The penalty value (red) has a cliff at the obstacle; the epigraph value (violet) folds smoothly. Same curves as the interactive slide.</figcaption></figure>
<p><b>One training round</b> has five steps: (1) the drones fly one episode; (2) for every moment, compute the smallest safe budget z*; (3) learn a model of how the world moves and what things cost; (4) train the two value networks with three signals (the HJB physics equation, the real outcome, and the correct slope of the value); (5) improve each drone's policy by following the value's slope through the learned world model. Training uses the full picture of all drones; flying uses only each drone's own sensors.</p>

<h2>5. Every RL model we used</h2>
<div class="model"><b class="n">EPI (our implementation)</b> — the paper's method, written by us in PyTorch. It has six kinds of neural networks:
<ul>
<li><b>Policy</b> (one per drone): sees its own sensors and Δt; layers 128-128-64-2; outputs an acceleration.</li>
<li><b>Return critic</b> (one per drone): sees the full state and the time left; layers 128-128-1; predicts the future cost.</li>
<li><b>Constraint critic</b> (one per drone): same input; predicts the worst future gap to an obstacle.</li>
<li><b>Dynamics model</b> (shared): predicts the next state from the state, all actions and Δt; trained from a memory of 50,000 past steps.</li>
<li><b>Cost model</b> and <b>constraint model</b> (one each per drone): predict the cost and the gap of an action.</li>
</ul>
Settings: discount 0.99 per second, learning rates 1e-4 (policy) and 1e-3 (critics, models), budget z between 0 and 10, 30,000 training episodes per run.</div>
<div class="model"><b class="n">EPI without the epigraph form</b> — the same code with one value function and a crash penalty: the "cliff" version the paper argues against. Used as a comparison.</div>
<div class="model"><b class="n">MAPPO-Lagrangian</b> — the paper's main competitor: multi-agent PPO (a popular RL algorithm) plus a "price" on crashes that rises automatically when the team crashes too often. We adapted it to uneven time steps. Settings: 5 PPO epochs per update, clip 0.2, learning rates 3e-4 / 1e-3.</div>
<div class="model"><b class="n">EPI+ upgrades</b> — four switches on top of EPI (section 8): U1 ensemble of 5 world models, U2 more exact critic equation, U3 safety shield, U4 seeing new obstacles.</div>
<div class="model"><b class="n">Safety shield (U3)</b> — not a neural network: a small math filter. For every nearby tower or drone it writes one rule the acceleration must satisfy (a second-order control barrier function), and nudges the policy's action just enough to satisfy all rules. A safe action is left untouched.</div>
<div class="model"><b class="n">Oscillator with exact answer</b> — two masses on springs whose best controller is known exactly (LQR, solved with SciPy). Used only for testing our math.</div>

<h2>6. The environment and the data</h2>
{table([
    ["Formation", "3", "2 towers", "fly into a triangle formation"],
    ["Target", "2", "1 tower", "each drone reaches its own pad"],
    ["Corridor", "3", "2 wide walls", "pass through a narrow gap"],
    ["Line", "3", "2 towers", "line up at the far side"],
    ["Cooperative navigation", "3", "none", "cover 3 landing pads"],
], ["Task", "Drones", "Obstacles", "Goal"])}
<ul>
<li><b>Physics:</b> position changes with speed; speed changes with the chosen acceleration minus friction (ṗ = v, v̇ = 2u − 2.5v).</li>
<li><b>Each episode:</b> 5 seconds, 50 decisions at random moments.</li>
<li><b>Data:</b> there is no dataset. The simulator creates every experience during training — about 1.5 million decisions per run.</li>
<li><b>How we score:</b> after training, 100 new test episodes per run; we count the share with a crash and the final distance to the goal.</li>
</ul>

<h2>7. What we found wrong in the paper (F1–F7)</h2>
{table([
    ["F1", "The 'ground truth' safety filter in the paper's oscillator test never acts: it watches positions while the control changes accelerations.", "We wrote a second-order filter: 4 crashes in 200 tests became 0."],
    ["F2", "The authors' simulator slows the robots once per step instead of per second, so the physics change with Δt.", "Ours follows the paper's equation."],
    ["F3", "Small mismatches between the code and the paper (budget range, hidden contact forces, time sampling).", "Logged."],
    ["F4", "The budget z* in the code is a rough shortcut, not the paper's formula.", "We use the formula."],
    ["F5", "One training target in the code misses a term in its math.", "Ours is exact on a test with a known answer."],
    ["F6", "The learned world model invented fake links between actions and the world, which misled the policy.", "Using the full state and a memory buffer removed most of them. <b>Needed for learning.</b>"],
    ["F7", "The value network did not know how much time was left in the episode, so its targets made no sense.", "We added 'time left' as an input. <b>Needed for learning.</b>"],
], ["#", "What was wrong (plain words)", "What we did"])}

<h2 class="break">8. What we improved</h2>
<h3>8.1 Our fixes made the paper's method learn</h3>
<figure><img src="charts/fixes_pilot.png"><figcaption>Figure 2. Formation after 1,000 training episodes (pilot runs, 1 seed, 20 test episodes). As published, the drones end far from the goal and crash in 90% of episodes. With our fixes F6 and F7 they get much closer with no crashes. With full training (30,000 episodes, 3 seeds), the fixed version reaches a distance of 0.077.</figcaption></figure>
<h3>8.2 Four upgrades, each aimed at a weakness the paper admits</h3>
{table([
    ["U1 Ensemble world model", "fails with noise", "5 world models; the policy plans against their average plus their disagreement", "Did not work: more crashes"],
    ["U2 Exact critic step", "worse with large Δt", "a more exact one-step version of the critic's equation", "Did not work: ended farther from goal"],
    ["U3 Safety shield", "safety is only learned", "math filter that corrects unsafe actions at run time", "<b>Worked</b>"],
    ["U4 Dynamic scenes", "cannot see new obstacles", "sees the nearest obstacles; trained with random new towers", "Mixed: helps only together with the shield"],
], ["Upgrade", "Weakness", "Idea", "Result"])}
<div class="box"><b>Our final method</b> is the paper's EPI + our fixes F6–F7 + the safety shield U3. We keep U1, U2 and U4 out, because the measurements showed they did not help.</div>

<h2>9. Results, with charts</h2>
<h3>9.1 Rebuilding the paper: EPI against its competitors</h3>
<figure><img src="charts/repro_distance.png"><figcaption>Figure 3. Final distance to the goal (lower is better), mean of 3 seeds with spread. EPI reaches the goal; MAPPO-Lagrangian ends far away on every task.</figcaption></figure>
<figure><img src="charts/repro_collisions.png"><figcaption>Figure 4. Share of test episodes with a crash. EPI still crashes in about 40% of Target episodes — the reason for our shield. MAPPO-Lagrangian's 0% on Target is not good news: it never gets near the goal.</figcaption></figure>
<figure><img src="charts/learning_curves.png"><figcaption>Figure 5. Learning curves: how close to the goal the drones are while training, over 30,000 episodes.</figcaption></figure>
{table(repro, ["Task", "Method", "Final distance (lower is better)", "Crash rate (lower is better)"])}
<h3>9.2 Our safety shield</h3>
<figure><img src="charts/shield.png"><figcaption>Figure 6. Crash rate of the same trained EPI drones without and with our shield, in normal episodes and when a tower suddenly appears. The shield more than halves crashes on Target and Corridor.</figcaption></figure>
<figure><img src="charts/shield_distance.png"><figcaption>Figure 7. The shield does not cost speed: the drones end just as close to their goals.</figcaption></figure>
{table(shield, ["Task", "Crashes, no shield", "Crashes, shield", "Tower appears, no shield", "Tower appears, shield", "Distance, off → on"])}
<h3>9.3 Each upgrade alone</h3>
<figure><img src="charts/ablation.png"><figcaption>Figure 8. Each upgrade switched on by itself (Formation, 10,000 episodes; 1–2 seeds). U1 and U4 alone end closer to the goal but crash far more; U2 ends farther away. Together, all four are worse than EPI.</figcaption></figure>
<div class="box bad"><b>Honest notes.</b> Some stress-test numbers use 2 seeds instead of 3, because we stopped the last training jobs to finish on time. The "as published" result is from a single pilot run. Under heavy noise, every version crashes often — this problem is still open.</div>

<h2 class="break">10. The technology we used</h2>
{table([
    ["Python 3.12", "the main programming language"], ["PyTorch", "all neural networks and training"], ["NumPy, SciPy", "the simulator; the exact answer for the oscillator"],
    ["pandas, Matplotlib", "collecting results; the charts in this report"], ["pytest", "63 automated tests"],
    ["Kaggle notebooks", "free cloud computers that ran all training (5 at a time)"], ["Git and GitHub", "saving and sharing the code"],
    ["three.js", "the 3D drones, towers and value surface in the presentation"], ["Chart.js", "the interactive charts"],
    ["MathML", "the equations on the slides"], ["Web Speech API", "the optional voice in the automated demo"],
    ["Python web server", "the live demo that streams our real code to the browser"], ["Google Chrome (headless)", "turning the slides and this report into PDF"],
], ["Tool", "What we used it for"])}

<h2>11. How we trained and tested</h2>
<ul>
<li><b>About 50 training runs</b>: 27 to rebuild the paper (3 tasks × 3 methods × 3 seeds), 9 with all upgrades, 6 for the stress tests, 8 for single upgrades, plus pilot runs used to find F6 and F7.</li>
<li>Each main run trained for 30,000 episodes and took 2–7 hours on a Kaggle computer. A graphics card (GPU) would not have helped: the networks are tiny and the simulator moves step by step.</li>
<li>Every Kaggle job first ran all 63 tests and would stop if any failed. The tests compare the code with exact known answers, physics rules and safety properties.</li>
<li>Every trained version was tested on 100 new episodes, plus 11 stress tests (shield on/off, towers appearing, noise, fixed time steps).</li>
</ul>

<h2>12. How to run it yourself</h2>
{table([
    ["Presentation without installing anything", "unzip <code>EPI_plus_presentation.zip</code> and open <code>index.html</code>"],
    ["Live demo with our real Python code", "unzip <code>EPI_plus_live_demo.zip</code>, run <code>start_live_demo.sh</code> (Linux/macOS) or <code>start_live_demo.bat</code> (Windows), open http://127.0.0.1:8000/live.html"],
    ["From the code folder", "<code>.venv/bin/python scripts/live_server.py</code>"],
    ["All tests", "<code>.venv/bin/pytest -q</code>"],
    ["One training run", "<code>.venv/bin/python scripts/train.py --algo epi --scenario formation --episodes 3000</code>"],
], ["What", "How"])}
<p>In the presentation: arrow keys move between slides and presenters, <b>N</b> shows the speaker notes, <b>T</b> switches light/dark.</p>

<h2>13. Limits and next steps</h2>
<ul>
<li>Only flat 2-D tasks; real robot simulators such as MuJoCo are the next step.</li>
<li>The shield assumes we know how the drones move and the exact shapes of obstacles. It is not a mathematical guarantee, because decisions are discrete and accelerations are limited.</li>
<li>U1 and U2 need tuning and more seeds; noise is still an open problem.</li>
</ul>

<h2 class="break">14. Every slide, one by one</h2>
<p>The presentation has a home page, one page per presenter, an automated demo and a live page — 30 slides in total. In this PDF every FAQ answer is shown open; in the live presentation they open when clicked.</p>
{slides_html}
</body></html>"""


def main():
    if not (EXP / "slides").exists() or not (REP / "charts").exists():
        sys.exit("Run scripts/export_pdf.py and scripts/report_charts.py first.")
    REP.mkdir(parents=True, exist_ok=True)
    page = REP / "report.html"
    page.write_text(build_html())
    chrome = next((shutil.which(c) for c in ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser") if shutil.which(c)), None)
    if not chrome:
        sys.exit("Google Chrome or Chromium is needed.")
    pdf = EXP / "EPI_plus_project_report.pdf"
    subprocess.run([chrome, "--headless=new", f"--user-data-dir={REP / '.chrome'}", "--no-pdf-header-footer",
                    f"--print-to-pdf={pdf}", page.as_uri()], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=180)
    shutil.rmtree(REP / ".chrome", ignore_errors=True)
    print(f"wrote {pdf.relative_to(ROOT)}  ({pdf.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
