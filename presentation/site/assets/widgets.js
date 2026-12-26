/* Interactive figures, charts from the real Kaggle results, and the live sandbox.
   Every widget only starts if its elements exist on the current page. Data comes from
   assets/data.js (window.EPI_DATA) and assets/pol_*.js (window.EPI_POLICIES). */
"use strict";
(() => {
  const $ = (s, r = document) => r.querySelector(s), $$ = (s, r = document) => [...r.querySelectorAll(s)];
  const D = window.EPI_DATA || {}, RESULTS = D.results || { groups: {} }, TESTS = D.tests, OSC = D.osc;
  const POLICIES = window.EPI_POLICIES || {};
  const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
  const fmt = (v, d = 2) => (v == null || isNaN(v)) ? "–" : Number(v).toFixed(d);
  const pct = v => (v == null || isNaN(v)) ? "–" : `${Math.round(100 * v)}%`;
  const G = RESULTS.groups || {}, grp = (m, sc) => G[`${m}|${sc}`];
  const SCS = ["formation", "target", "corridor"];
  const pendingHTML = what => `<div class="pending"><b>Still training</b><span class="small">${what} are trained on Kaggle. This panel fills in when the page is rebuilt with the finished runs.</span></div>`;
  const onShow = (id, f) => DECK.onShow(id, f);

  /* ---------- canvas utils (layout units, crisp inside the scaled stage) */
  function fitCanvas(c) {
    const w = c.clientWidth, h = c.clientHeight, k = DECK.scale() * Math.min(devicePixelRatio || 1, 2);
    const W = Math.max(1, Math.round(w * k)), H = Math.max(1, Math.round(h * k));
    if (c.width !== W || c.height !== H) { c.width = W; c.height = H; }
    const ctx = c.getContext("2d"); ctx.setTransform(k, 0, 0, k, 0, 0); return { ctx, w, h };
  }
  function drawScene(c, env, o = {}) {
    const { ctx, w, h } = fitCanvas(c), S = Math.min(w, h) / 2.12, cx = w / 2, cy = h / 2;
    const X = x => cx + x * S, Y = y => cy - y * S;
    ctx.fillStyle = css("--panel"); ctx.fillRect(0, 0, w, h);
    ctx.strokeStyle = css("--line"); ctx.lineWidth = 1;
    for (let g = -1; g <= 1.001; g += 0.25) { ctx.beginPath(); ctx.moveTo(X(g), Y(-1)); ctx.lineTo(X(g), Y(1)); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(X(-1), Y(g)); ctx.lineTo(X(1), Y(g)); ctx.stroke(); }
    ctx.strokeStyle = css("--muted"); ctx.lineWidth = 1.5; ctx.strokeRect(X(-1), Y(1), 2 * S, 2 * S);
    env.obstacles.forEach((p, k) => {
      const sp = env.spawned[k]; ctx.beginPath(); ctx.arc(X(p[0]), Y(p[1]), env.obsR[k] * S, 0, 7);
      ctx.fillStyle = sp ? css("--bad") : css("--muted"); ctx.globalAlpha = sp ? 0.28 : 0.25; ctx.fill(); ctx.globalAlpha = 1;
      ctx.strokeStyle = sp ? css("--bad") : css("--muted"); ctx.lineWidth = sp ? 2.5 : 1.5; ctx.stroke(); });
    (env.sc.nearest ? env.sc.goals : env.goals()).forEach(g => { ctx.beginPath(); ctx.arc(X(g[0]), Y(g[1]), 9, 0, 7); ctx.strokeStyle = css("--safe"); ctx.lineWidth = 3; ctx.stroke();
      ctx.beginPath(); ctx.arc(X(g[0]), Y(g[1]), 3, 0, 7); ctx.fillStyle = css("--safe"); ctx.fill(); });
    const col = o.color || css("--epi");
    if (o.trails) o.trails.forEach(tr => { ctx.beginPath(); tr.forEach((p, k) => k ? ctx.lineTo(X(p[0]), Y(p[1])) : ctx.moveTo(X(p[0]), Y(p[1])));
      ctx.strokeStyle = col; ctx.globalAlpha = 0.45; ctx.lineWidth = 2.5; ctx.stroke(); ctx.globalAlpha = 1; });
    env.pos.forEach((p, i) => { const r = Math.max(env.radii[i] * S, 6);
      ctx.beginPath(); ctx.arc(X(p[0]), Y(p[1]), r, 0, 7); ctx.fillStyle = col; ctx.fill();
      if (o.hit && o.hit[i]) { ctx.beginPath(); ctx.arc(X(p[0]), Y(p[1]), r + 8, 0, 7); ctx.strokeStyle = css("--bad"); ctx.lineWidth = 3.5; ctx.stroke(); }
      if (o.shielded && o.shielded[i]) { ctx.beginPath(); ctx.arc(X(p[0]), Y(p[1]), r + 4, 0, 7); ctx.setLineDash([4, 4]); ctx.strokeStyle = css("--safe"); ctx.lineWidth = 2.5; ctx.stroke(); ctx.setLineDash([]); } });
  }
  const toWorld = (c, e) => { const r = c.getBoundingClientRect(), k = DECK.scale(), w = c.clientWidth, h = c.clientHeight, S = Math.min(w, h) / 2.12;
    return [((e.clientX - r.left) / k - w / 2) / S, -((e.clientY - r.top) / k - h / 2) / S]; };

  /* ---------- policies */
  const polKey = (tag, sc) => POLICIES[`${tag}_${sc}`];
  const parity = {};
  for (const [k, p] of Object.entries(POLICIES)) { try { parity[k] = SIM.parityError(p); } catch (e) { parity[k] = NaN; } }
  function goalSeek(env) {
    const g = env.goals(); return env.pos.map((p, i) => { const d = [g[i][0] - p[0] - 0.5 * env.vel[i][0], g[i][1] - p[1] - 0.5 * env.vel[i][1]];
      const n = Math.hypot(...d) || 1; return [d[0] / n, d[1] / n].map(v => SIM.clip(v * 1.2, -1, 1)); });
  }
  // real-time loop for the 3D views: f(dtSeconds) every animation frame
  const rafLoop = f => { let last = performance.now(); const t = now => { const d = Math.min(0.1, (now - last) / 1000); last = now; try { f(d); } catch (e) { console.error(e); } requestAnimationFrame(t); }; requestAnimationFrame(t); };
  const use3D = typeof Drones3D !== "undefined" && Drones3D.available();
  // animation loop; starts on the next tick so the widget's state is set up first
  const loop = f => { const t = () => { try { f(); } catch (e) { console.error(e); } setTimeout(() => requestAnimationFrame(t), 50); }; setTimeout(t, 0); };

  /* ---------- charts */
  function chartOpts({ x, y, legend = true, yMin, yMax }) {
    const ink = css("--mute"), grid = css("--line"), font = { family: css("--f-body"), size: 18 };
    return { responsive: true, maintainAspectRatio: false, animation: false,
      plugins: { legend: { display: legend, labels: { color: css("--ink"), boxWidth: 18, font } } },
      scales: { x: { title: { display: !!x, text: x, color: ink, font }, ticks: { color: ink, maxTicksLimit: 9, font }, grid: { color: grid } },
        y: { title: { display: !!y, text: y, color: ink, font }, ticks: { color: ink, font }, grid: { color: grid }, min: yMin, max: yMax } } };
  }
  const charts = {};
  const chart = (id, cfg) => { if (typeof Chart === "undefined") return null; if (charts[id]) charts[id].destroy(); charts[id] = new Chart($(`#${id}`), cfg); return charts[id]; };
  const METHOD = { epi: ["EPI (reproduced)", "--epi"], noepi: ["EPI w/o epigraph", "--muted"], mappolag: ["MAPPO-Lagrangian", "--m2"] };

  /* ---------- hero: trained policy flying Formation (3D drones) */
  if ($("#hero-canvas")) {
    const c = $("#hero-canvas"), sc = "formation", pol = polKey("epiplus", sc) || polKey("epi", sc), plus = pol && pol.tag === "epiplus";
    $("#hero-hud").textContent = pol ? `Live · trained ${plus ? "EPI+" : "EPI"} policy flying Formation · drag to orbit` : "Formation";
    const view = use3D ? Drones3D.View(c, { color: plus ? "--plus" : "--epi", autoOrbit: true, radius: 2.15, phi: 0.82 }) : null;
    let env, trails, hit = [], acc = 0; const DT = 0.1;
    const reset = sd => { env = new SIM.Env(sc, { obsMode: pol ? pol.obs_mode : "official", seed: sd }); trails = env.pos.map(p => [p.slice()]); view && view.sync(env, { trails, snap: true, rebuild: true }); };
    reset(3);
    rafLoop(rdt => { if (!DECK.isCur(c)) return; acc += rdt;
      while (acc >= DT) { acc -= DT; let a = pol ? SIM.policyAct(pol, env.observations(), DT) : goalSeek(env); if (plus) a = SIM.shield(env, a).actions;
        hit = env.step(a, DT).collided; env.pos.forEach((p, i) => { trails[i].push(p.slice()); if (trails[i].length > 70) trails[i].shift(); });
        if (env.t > 7) reset(3 + Math.floor(Math.random() * 1e6)); }
      if (view) { view.sync(env, { trails, hit }); view.render(); } else drawScene(c, env, { color: css(plus ? "--plus" : "--epi"), trails, hit }); });
  }

  if ($("#nruns") && RESULTS.n_runs) $("#nruns").textContent = `${RESULTS.n_runs} training runs on Kaggle`;

  /* ---------- at-a-glance numbers (hub) */
  if ($("#glance")) {
    const e = grp("epi", "formation"), m = grp("mappolag", "formation"), es = grp("epistress", "target");
    const box = $("#glance");
    if (!e || !m) box.innerHTML = pendingHTML("The headline numbers");
    else {
      const ratio = m.final_dist.mean / e.final_dist.mean;
      const tv = es?.stress?.standard?.violation_rate?.mean, ts = es?.stress?.shield?.violation_rate?.mean;
      box.innerHTML = `
        <div class="card rise" style="--i:1"><span class="tag">Reproduced</span><span class="big grad">${Math.round(ratio)}×</span><span class="d">closer to the goal than MAPPO-Lagrangian on Formation (final distance ${fmt(e.final_dist.mean, 3)} vs ${fmt(m.final_dist.mean, 2)}, 3 seeds)</span></div>
        <div class="card rise" style="--i:2"><span class="tag">Audited</span><span class="big grad">7</span><span class="d">findings about the paper and its code; two of them were needed before EPI learned at all</span></div>
        <div class="card rise" style="--i:3"><span class="tag">Improved</span><span class="big grad">${pct(tv)} → ${pct(ts)}</span><span class="d">collision rate on Target when our safety shield (U3) is added to EPI, with no loss in distance to goal</span></div>`;
    }
  }

  /* ---------- epigraph plot */
  if ($("#epi-plot")) {
    const c = $("#epi-plot"), zS = $("#z-slider"), pen = $("#show-penalty");
    const vret = x => 1.6 * Math.abs(x - 0.85) + 0.15, vcons = x => 0.9 * Math.exp(-((x + 0.1) ** 2) / 0.05) - 0.45;
    const draw = () => {
      const z = +zS.value; $("#z-out").textContent = z.toFixed(2);
      const { ctx, w, h } = fitCanvas(c), pad = 50;
      const X = x => pad + (x + 1) / 2 * (w - 2 * pad), Y = y => h - pad - (y + 0.8) / 4.0 * (h - 2 * pad);
      ctx.fillStyle = css("--panel"); ctx.fillRect(0, 0, w, h);
      ctx.strokeStyle = css("--line"); ctx.lineWidth = 1.5; ctx.beginPath(); ctx.moveTo(pad, Y(0)); ctx.lineTo(w - pad, Y(0)); ctx.stroke();
      ctx.fillStyle = css("--mute"); ctx.font = `18px ${css("--f-body")}`; ctx.fillText("0", 18, Y(0) + 6); ctx.fillText("position along the path →", w / 2 - 110, h - 14);
      ctx.fillStyle = css("--bad"); ctx.globalAlpha = 0.08; ctx.fillRect(X(-0.25), pad / 2, X(0.05) - X(-0.25), h - pad * 1.5); ctx.globalAlpha = 1;
      const line = (f, col, wd = 3, dash = []) => { ctx.beginPath(); for (let i = 0; i <= 300; i++) { const x = -1 + 2 * i / 300; i ? ctx.lineTo(X(x), Y(f(x))) : ctx.moveTo(X(x), Y(f(x))); }
        ctx.strokeStyle = col; ctx.lineWidth = wd; ctx.setLineDash(dash); ctx.stroke(); ctx.setLineDash([]); };
      line(x => vret(x) - z, css("--epi"), 2.5, [8, 6]); line(vcons, css("--safe"), 2.5, [8, 6]);
      if (pen.checked) line(x => vret(x) + (x > -0.25 && x < 0.05 ? 2.2 : 0) - z, css("--bad"), 3);
      for (let i = 0; i < 300; i++) { const x0 = -1 + 2 * i / 300, x1 = -1 + 2 * (i + 1) / 300, f = x => Math.max(vcons(x), vret(x) - z);
        ctx.beginPath(); ctx.moveTo(X(x0), Y(f(x0))); ctx.lineTo(X(x1), Y(f(x1))); ctx.strokeStyle = css("--plus"); ctx.lineWidth = vret(x0) - z > vcons(x0) ? 5 : 7; ctx.stroke(); }
      ctx.fillStyle = css("--mute"); ctx.fillText("obstacle", X(-0.22), pad / 2 + 16);
    };
    zS.oninput = draw; pen.onchange = draw; onShow("epigraph", draw);
  }

  /* ---------- 3D value landscape */
  if ($("#surf-canvas")) (() => {
    const box = $("#surf-box"), c = $("#surf-canvas");
    if (typeof THREE === "undefined") { $("#surf-hud").textContent = "3D library could not load (offline?)"; return; }
    const renderer = new THREE.WebGLRenderer({ canvas: c, antialias: true, alpha: true });
    const scene = new THREE.Scene(), cam = new THREE.PerspectiveCamera(40, 16 / 9, 0.1, 50);
    let theta = 0.9, phi = 0.95, radius = 4.2, mode = "epi", auto = true;
    const N = 90, geo = new THREE.PlaneGeometry(2, 2, N, N); geo.rotateX(-Math.PI / 2);
    const sc = SIM.SCEN.formation, goal = sc.goals[1], obs = sc.obs, R = sc.obsR, ra = sc.r;
    const val = (x, y) => { const dist = Math.hypot(x - goal[0], y - goal[1]); let worst = -Infinity;
      obs.forEach((o, k) => { worst = Math.max(worst, ra + R[k] - Math.hypot(x - o[0], y - o[1])); });
      if (mode === "pen") return 0.45 * dist + (worst > 0 ? 1.0 : 0);
      return Math.max(0.45 * dist, 2.2 * worst + 0.25 + 0.45 * dist * 0.4); };
    const mesh = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.75, metalness: 0.05, side: THREE.DoubleSide })); scene.add(mesh);
    const wire = new THREE.LineSegments(new THREE.WireframeGeometry(geo), new THREE.LineBasicMaterial({ transparent: true, opacity: 0.12 })); scene.add(wire);
    scene.add(new THREE.AmbientLight(0xffffff, 0.55)); const dl = new THREE.DirectionalLight(0xffffff, 0.8); dl.position.set(2, 4, 1); scene.add(dl);
    const goalM = new THREE.Mesh(new THREE.SphereGeometry(0.045, 16, 16), new THREE.MeshBasicMaterial()); scene.add(goalM);
    function rebuild() {
      const pos = geo.attributes.position, cols = new Float32Array(pos.count * 3);
      const lo = new THREE.Color(css("--epi")), hi = new THREE.Color(css("--plus")), wall = new THREE.Color(css("--bad"));
      for (let i = 0; i < pos.count; i++) { const x = pos.getX(i), y = -pos.getZ(i), v = val(x, y); pos.setY(i, v * 0.9);
        const col = (mode === "pen" && v > 0.45 * Math.hypot(x - goal[0], y - goal[1]) + 0.5) ? wall : lo.clone().lerp(hi, Math.min(1, v / 1.2));
        cols.set([col.r, col.g, col.b], i * 3); }
      pos.needsUpdate = true; geo.setAttribute("color", new THREE.BufferAttribute(cols, 3)); geo.computeVertexNormals();
      wire.geometry.dispose(); wire.geometry = new THREE.WireframeGeometry(geo); wire.material.color = new THREE.Color(css("--ink"));
      goalM.material.color = new THREE.Color(css("--safe")); goalM.position.set(goal[0], val(goal[0], goal[1]) * 0.9 + 0.05, -goal[1]);
      $("#surf-hud").textContent = mode === "epi" ? "Epigraph value Ṽ: smooth" : "Penalty value: walls at obstacles"; draw();
    }
    function draw() {
      renderer.setPixelRatio(DECK.scale() * Math.min(devicePixelRatio || 1, 2)); renderer.setSize(box.clientWidth, box.clientHeight, false);
      cam.aspect = box.clientWidth / Math.max(1, box.clientHeight); cam.updateProjectionMatrix();
      cam.position.set(radius * Math.sin(phi) * Math.cos(theta), radius * Math.cos(phi), radius * Math.sin(phi) * Math.sin(theta)); cam.lookAt(0, 0.3, 0);
      renderer.render(scene, cam);
    }
    let drag = null;
    c.addEventListener("pointerdown", e => { auto = false; drag = [e.clientX, e.clientY]; c.setPointerCapture(e.pointerId); });
    c.addEventListener("pointermove", e => { if (!drag) return; theta += (e.clientX - drag[0]) * 0.01; phi = Math.max(0.2, Math.min(1.45, phi - (e.clientY - drag[1]) * 0.01)); drag = [e.clientX, e.clientY]; draw(); });
    c.addEventListener("pointerup", () => drag = null);
    c.addEventListener("wheel", e => { e.preventDefault(); radius = Math.max(2.4, Math.min(7, radius + e.deltaY * 0.003)); draw(); }, { passive: false });
    const setMode = m => { mode = m; $("#surf-epi").classList.toggle("on", m === "epi"); $("#surf-pen").classList.toggle("on", m === "pen"); rebuild(); };
    $("#surf-epi").onclick = () => setMode("epi"); $("#surf-pen").onclick = () => setMode("pen");
    (function spin() { if (auto && DECK.isCur(box)) { theta += 0.003; draw(); } requestAnimationFrame(spin); })();
    onShow("landscape", rebuild);
  })();

  /* ---------- pipeline */
  if ($("#pipeline")) {
    const svg = $("#pipeline");
    const nodes = [
      { id: "roll", x: 10, y: 120, t: "Rollout", s: "50 steps, irregular Δt", d: `<span class="tag">Data collection</span><span class="k">Rollout</span><p class="d">Each agent acts from its own observation and the current Δt. The environment integrates the continuous-time physics for that Δt. One episode of 50 decisions (5 s) is one batch.</p>` },
      { id: "outer", x: 165, y: 40, t: "Outer step", s: "z* (Eq. 8)", d: `<span class="tag">Outer optimization</span><span class="k">Budget z*</span><p class="d">For every state, the smallest budget z that keeps the epigraph value non-positive. Feasible states get z* = V<sub>ret</sub>. The networks never take z as input, so execution needs no search.</p>` },
      { id: "model", x: 165, y: 200, t: "Models", s: "f, l, c (Eq. 17)", d: `<span class="tag">Learned models</span><span class="k">Dynamics and costs</span><p class="d">Regression on observed transitions from a replay buffer (our fix F6). The actor plans through these models, so their action gradients must be right.</p>` },
      { id: "critic", x: 360, y: 120, t: "Critic", s: "res + tgt + VGI", d: `<span class="tag">Inner optimization</span><span class="k">Two critics, three losses</span><p class="d">Return and constraint critics trained with the HJB residual (Eq. 10), the rollout target (Eq. 11) and value-gradient iteration (Eq. 12).</p>` },
      { id: "actor", x: 560, y: 120, t: "Actor", s: "Hamiltonian (Eq. 18)", d: `<span class="tag">Policy update</span><span class="k">Actor</span><p class="d">Each agent's policy minimizes the epigraph Hamiltonian through the learned models, using the critic's state gradient. Our oracle test (F7) showed this step works when the critic gradient is right.</p>` },
    ];
    const W = 170, H = 62, byId = Object.fromEntries(nodes.map(n => [n.id, n]));
    const edges = [["roll", "outer"], ["roll", "model"], ["outer", "critic"], ["model", "critic"], ["critic", "actor"], ["model", "actor"]];
    let html = `<defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" style="fill:var(--mute)"/></marker></defs>`;
    edges.forEach(([a, b]) => { const A = byId[a], B = byId[b]; html += `<path class="edge" d="M${A.x + W - 24},${A.y + H / 2} C${A.x + W + 30},${A.y + H / 2} ${B.x - 40},${B.y + H / 2} ${B.x},${B.y + H / 2}"/>`; });
    html += `<path class="edge" d="M${byId.actor.x + 75},${byId.actor.y + H} C${byId.actor.x + 75},290 ${byId.roll.x + 75},290 ${byId.roll.x + 75},${byId.roll.y + H + 4}"/><text class="lbl" x="290" y="284">next episode with the updated policy</text>`;
    nodes.forEach(n => { html += `<g class="node" data-id="${n.id}" tabindex="0" role="button" aria-label="${n.t}"><rect x="${n.x}" y="${n.y}" width="${W - 20}" height="${H}" rx="12"/><text x="${n.x + 14}" y="${n.y + 27}">${n.t}</text><text class="sub" x="${n.x + 14}" y="${n.y + 47}">${n.s}</text></g>`; });
    svg.innerHTML = html;
    const pick = id => { $$(".node", svg).forEach(g => g.classList.toggle("sel", g.dataset.id === id)); $("#pipe-detail").innerHTML = byId[id].d; };
    svg.addEventListener("click", e => { const g = e.target.closest(".node"); if (g) pick(g.dataset.id); });
    svg.addEventListener("keydown", e => { const g = e.target.closest(".node"); if (g && (e.key === "Enter" || e.key === " ")) { e.preventDefault(); pick(g.dataset.id); } });
    pick("critic");
  }

  /* ---------- interactive environment explorer (m3): trained EPI policy as 3D drones */
  if ($("#arena")) {
    const c = $("#arena"), sel = $("#arena-scen"), dtS = $("#arena-dt"), info = $("#arena-info");
    let env, trails, hit = [], playing = true, hits = 0, acc = 0;
    const desc = { formation: "3 drones, 2 towers · reach a triangle formation", target: "2 drones, 1 tower · each reaches its own pad",
      corridor: "3 drones, 2 wide towers · fly through the gap", line: "3 drones, 2 towers · line up at the far side", coop_nav: "3 drones · cover 3 landing pads" };
    const pol = () => polKey("epi", sel.value);
    const drop = w => { if (env.pos.some(p => Math.hypot(p[0] - w[0], p[1] - w[1]) < 0.11)) return; env.addObstacle(w, 0.07); };
    const view = use3D ? Drones3D.View(c, { color: "--epi", onDrop: drop, radius: 2.3, phi: 0.86 }) : null;
    if (!view) c.addEventListener("click", e => drop(toWorld(c, e)));
    function reset() { const p = pol(); env = new SIM.Env(sel.value, { obsMode: p ? p.obs_mode : "official", seed: 7 + Math.floor(Math.random() * 1e5) });
      trails = env.pos.map(q => [q.slice()]); hits = 0; acc = 0; view && view.sync(env, { trails, snap: true, rebuild: true }); }
    function info_() { const p = pol();
      $("#arena-hud").textContent = p ? `Trained EPI policy (${p.run}) · drag to orbit · click the ground to drop a tower` : "Goal-seeking stand-in · click the ground to drop a tower";
      info.innerHTML = `<b>${sel.options[sel.selectedIndex].text}</b><br><span class="small">${desc[sel.value]}</span><br><span class="xs">t = ${env.t.toFixed(1)} s · collision steps ${hits} · towers dropped ${env.obstacles.length - env.sc.obs.length}</span>`; }
    rafLoop(rdt => { if (!DECK.isCur(c)) return; const dt = +dtS.value, p = pol();
      if (playing) { acc += rdt; while (acc >= dt) { acc -= dt;
        const r = env.step(p ? SIM.policyAct(p, env.observations(), dt) : goalSeek(env), dt); hit = r.collided; hits += hit.filter(Boolean).length;
        env.pos.forEach((q, i) => { trails[i].push(q.slice()); if (trails[i].length > 90) trails[i].shift(); });
        if (env.t > 7) reset(); } }
      if (view) { view.sync(env, { trails, hit }); view.render(); } else drawScene(c, env, { color: css("--epi"), trails, hit });
      info_(); });
    sel.onchange = reset; $("#arena-reset").onclick = reset;
    $("#arena-play").onclick = () => { playing = !playing; $("#arena-play").textContent = playing ? "Pause" : "Play"; };
    dtS.oninput = () => $("#arena-dt-out").textContent = (+dtS.value).toFixed(2); $("#arena-dt-out").textContent = (+dtS.value).toFixed(2);
    reset();
  }
  if ($("#dt-hist")) {
    const r = SIM.rng(11);
    const drawDt = () => { const dts = SIM.dirichletDts(r, 50, 5.0), cnt = new Array(12).fill(0);
      dts.forEach(d => cnt[Math.min(11, Math.floor(d / 0.03))]++);
      chart("dt-hist", { type: "bar", data: { labels: Array.from({ length: 12 }, (_, k) => (k * 0.03).toFixed(2)), datasets: [{ data: cnt, backgroundColor: css("--epi"), borderRadius: 4 }] },
        options: chartOpts({ x: "Δt (s)", y: "decisions", legend: false }) });
      $("#dt-stats").textContent = `this episode: smallest Δt ${Math.min(...dts).toFixed(3)} s, largest ${Math.max(...dts).toFixed(3)} s, total 5.0 s`; };
    $("#dt-resample").onclick = drawDt; onShow("dt", drawDt);
  }

  /* ---------- oscillator */
  if ($("#osc-plot")) {
    const ids = ["osc-gap", "osc-v1", "osc-v2"];
    const run = () => { ids.forEach(id => $(`#${id}-out`).textContent = (+$(`#${id}`).value).toFixed(2));
      if (!OSC) return; const gap = +$("#osc-gap").value, v1 = +$("#osc-v1").value, v2 = +$("#osc-v2").value;
      const sim = mode => { let x = [0.5 - gap, v1, 0.5, v2]; const out = [x[0] - x[2]];
        for (let k = 0; k < 30; k++) { const { u } = SIM.oscControl(x, OSC.K, mode, 5); x = SIM.oscStep(x, u, 0.05); out.push(x[0] - x[2]); } return out; };
      const t = Array.from({ length: 31 }, (_, k) => (k * 0.05).toFixed(2)), a = sim("first_order"), b = sim("hocbf");
      chart("osc-plot", { type: "line", data: { labels: t, datasets: [
        { label: "paper's first-order CBF", data: a, borderColor: css("--bad"), pointRadius: 0, borderWidth: 3 },
        { label: "our high-order CBF", data: b, borderColor: css("--safe"), pointRadius: 0, borderWidth: 3 },
        { label: "limit 0.02", data: t.map(() => 0.02), borderColor: css("--mute"), borderDash: [6, 5], pointRadius: 0, borderWidth: 2 }] },
        options: chartOpts({ x: "time (s)", y: "x₁ − x₂" }) });
      const va = Math.max(...a) > 0.02, vb = Math.max(...b) > 0.02;
      $("#osc-verdict").innerHTML = `<span style="color:var(--bad)">●</span> paper's CBF: ${va ? "<b>crosses the limit</b>" : "stays safe"} &nbsp; <span style="color:var(--safe)">●</span> ours: ${vb ? "<b>crosses the limit</b>" : "stays safe"}`; };
    ids.forEach(id => $(`#${id}`).oninput = run); onShow("oscillator", run);
  }

  /* ---------- tests */
  if ($("#testlist")) {
    const list = $("#testlist"), f = $("#test-filter");
    if (!TESTS || !TESTS.cases) list.innerHTML = pendingHTML("The pytest report");
    else {
      const pass = TESTS.cases.filter(t => t.status === "pass").length;
      $("#test-summary").innerHTML = `<span class="big grad" style="font-size:72px">${pass}/${TESTS.cases.length}</span><span class="small">tests passed on Kaggle in ${TESTS.time} s</span>`;
      $("#test-source").textContent = TESTS.source || "";
      const render = () => { const q = f.value.toLowerCase();
        list.innerHTML = TESTS.cases.filter(t => !q || (t.file + t.name).toLowerCase().includes(q)).map(t =>
          `<div class="t"><span class="s ${t.status}">${t.status === "pass" ? "✓" : "✗"}</span><span>${t.file.replace("tests/", "")} :: ${t.name}</span><span class="d">${t.time}s</span></div>`).join(""); };
      f.oninput = render; render();
    }
  }

  /* ---------- live code */
  if ($("#code-edit")) {
    const DEFAULT = `// Project u onto the half-spaces a . u >= b, then clip to the actuator box.
// cons: array of [a, b] with a = [ax, ay]. Returns the filtered action.
function project(u0, cons, passes = 5) {
  let u = u0.slice();
  for (let pass = 0; pass < passes; pass++) {
    let changed = false;
    for (const [a, b] of cons) {
      const aa = a[0] * a[0] + a[1] * a[1];
      if (aa < 1e-12) continue;
      const slack = a[0] * u[0] + a[1] * u[1] - b;
      if (slack < 0) {              // violated: move along a by the missing amount
        u[0] += (-slack / aa) * a[0];
        u[1] += (-slack / aa) * a[1];
        changed = true;
      }
    }
    u = [Math.max(-1, Math.min(1, u[0])), Math.max(-1, Math.min(1, u[1]))];
    if (!changed) break;
  }
  return u;
}`;
    const ed = $("#code-edit"); ed.value = DEFAULT;
    const cons = (env, i) => { const res = [], p = env.pos[i], v = env.vel[i], s = env.sens, d = env.damp;
      env.obstacles.forEach((o, k) => { const dp = [p[0] - o[0], p[1] - o[1]], R = env.radii[i] + env.obsR[k] + 0.02;
        const h = dp[0] ** 2 + dp[1] ** 2 - R * R, hd = 2 * (dp[0] * v[0] + dp[1] * v[1]);
        res.push([[2 * s * dp[0], 2 * s * dp[1]], -(2 * (v[0] ** 2 + v[1] ** 2) + 2 * (dp[0] * -d * v[0] + dp[1] * -d * v[1]) + 8 * hd + 16 * h)]); });
      return res; };
    const runTests = () => {
      const out = []; let project;
      try { project = new Function(`${ed.value}; return project;`)(); } catch (e) { $("#code-results").innerHTML = `<div class="t"><span class="s fail">✗</span><span>code does not parse: ${e.message}</span><span></span></div>`; return; }
      const T = (name, f) => { try { const ok = f(); out.push([name, ok === true, ok === true ? "" : String(ok)]); } catch (e) { out.push([name, false, e.message]); } };
      T("safe action is unchanged", () => { const u = project([0.3, -0.2], [[[1, 0], -1], [[0, 1], -1]]); return Math.abs(u[0] - 0.3) + Math.abs(u[1] + 0.2) < 1e-9 || `got ${u}`; });
      T("output satisfies a feasible constraint", () => { const u = project([-0.5, 0], [[[1, 0], 0.2]]); return u[0] >= 0.2 - 1e-9 || `a·u = ${u[0].toFixed(3)} < 0.2`; });
      T("stays inside the actuator box", () => { const u = project([0.9, 0.9], [[[1, 1], 3]]); return (Math.abs(u[0]) <= 1 && Math.abs(u[1]) <= 1) || `got ${u}`; });
      T("head-on approach never collides (60 steps)", () => { const env = new SIM.Env("target", { seed: 1 }); env.pos[0] = [0.5, 0.2]; env.pos[1] = [-0.9, -0.9];
        for (let k = 0; k < 60; k++) { const r = env.step([project([0, 1], cons(env, 0)), [0, 0]], 0.05); if (r.collided[0]) return `collided at step ${k}`; } return true; });
      const nPass = out.filter(o => o[1]).length;
      $("#code-results").innerHTML = `<div class="t"><span></span><b>${nPass}/${out.length} passed</b><span></span></div>` + out.map(([n, ok, msg]) => `<div class="t"><span class="s ${ok ? "pass" : "fail"}">${ok ? "✓" : "✗"}</span><span>${n}${msg ? ` — ${msg}` : ""}</span><span></span></div>`).join("");
    };
    $("#code-reset").onclick = () => { ed.value = DEFAULT; runTests(); };
    $("#code-break").onclick = () => { ed.value = ed.value.replace("u[0] += (-slack / aa) * a[0];", "u[0] -= (-slack / aa) * a[0];"); };
    $("#code-run").onclick = runTests; ed.addEventListener("keydown", e => e.stopPropagation()); onShow("code", runTests);
  }

  /* ---------- reproduction curves */
  if ($("#rep-curve")) {
    const sel = $("#rep-scen"), met = $("#rep-metric");
    sel.innerHTML = SCS.map(s => `<option>${s}</option>`).join("");
    const draw = () => { const sc = sel.value, meths = ["epi", "noepi", "mappolag"].filter(m => grp(m, sc));
      if (!meths.length) { $("#rep-side").innerHTML = pendingHTML("The reproduction runs"); return; }
      const yl = { mean_dist: "mean distance to goal", violated: "fraction of episodes with a collision", reward: "cumulative reward" }[met.value];
      const base = chartOpts({ x: "training episode", y: yl });
      chart("rep-curve", { type: "line", data: { datasets: meths.map(m => { const g = grp(m, sc); return { label: METHOD[m][0], data: g.curve.episode.map((e, k) => ({ x: e, y: g.curve[met.value][k] })),
        borderColor: css(METHOD[m][1]), pointRadius: 0, borderWidth: 3, tension: 0.2 }; }) },
        options: { ...base, parsing: false, scales: { ...base.scales, x: { ...base.scales.x, type: "linear" } } } });
      $("#rep-side").innerHTML = meths.map(m => { const g = grp(m, sc);
        return `<div class="card tight"><span class="tag" style="color:${css(METHOD[m][1])}">${METHOD[m][0]}</span><div class="row" style="gap:36px">
          <div class="col" style="gap:0"><span class="k">${fmt(g.final_dist.mean, 3)}</span><span class="xs">final distance</span></div>
          <div class="col" style="gap:0"><span class="k">${pct(g.violation_rate.mean)}</span><span class="xs">episodes with a collision</span></div></div></div>`; }).join("")
        + `<p class="xs">100 held-out episodes per seed, mean over ${grp(meths[0], sc).seeds.length} seeds, 30k training episodes.</p>`; };
    sel.onchange = draw; met.onchange = draw; onShow("repro", draw);
  }
  if ($("#rep-summary")) {
    const rows = SCS.flatMap(sc => ["epi", "noepi", "mappolag"].filter(m => grp(m, sc)).map(m => [sc, m]));
    if (!rows.length) $("#rep-summary").innerHTML = pendingHTML("The reproduction runs");
    else {
      const best = sc => { const ms = ["epi", "noepi", "mappolag"].filter(m => grp(m, sc)); return ms.reduce((a, b) => grp(a, sc).final_dist.mean <= grp(b, sc).final_dist.mean ? a : b); };
      $("#rep-summary").innerHTML = `<table class="tbl"><tr><th>Scenario</th><th>Method</th><th class="num">Seeds</th><th class="num">Final distance ↓</th><th class="num">Episodes with a collision ↓</th><th class="num">Reward ↑</th></tr>
        ${rows.map(([sc, m]) => { const g = grp(m, sc), w = best(sc) === m; return `<tr><td>${sc}</td><td>${METHOD[m][0]}</td><td class="num">${g.seeds.length}</td>
          <td class="num ${w ? "win" : ""}">${fmt(g.final_dist.mean, 3)} ± ${fmt(g.final_dist.std, 3)}</td><td class="num">${pct(g.violation_rate.mean)}</td><td class="num">${fmt(g.reward.mean, 1)}</td></tr>`; }).join("")}</table>`;
    }
  }

  /* ---------- EPI vs EPI+ stress chart */
  if ($("#plus-chart")) {
    const view = $("#plus-view"), met = $("#plus-metric");
    const draw = () => { const v = view.value, m = met.value;
      const map = { shield: [["standard", "shield"], ["shield off", "shield on"]], spawn: [["standard", "spawn", "spawn_shield"], ["no spawn", "obstacle spawned", "spawned + shield"]],
        noise: [["standard", "noise_0.3", "noise_0.6", "noise_1.0"], ["no noise", "σ 0.3", "σ 0.6", "σ 1.0"]],
        dt: [["dt_0.03", "dt_0.05", "dt_0.1", "dt_0.15", "dt_0.2"], ["Δt 0.03", "0.05", "0.1", "0.15", "0.2"]] }[v];
      const scs = SCS.filter(sc => grp("epistress", sc)?.stress || grp("epiplus", sc)?.stress);
      if (!scs.length) { $("#plus-notes").innerHTML = pendingHTML("The stress tests"); return; }
      const val = (meth, sc, st) => grp(meth, sc)?.stress?.[st]?.[m]?.mean ?? null;
      chart("plus-chart", { type: "bar", data: { labels: scs.flatMap(sc => map[1].map(l => [sc, l])),
        datasets: [{ label: "EPI", data: scs.flatMap(sc => map[0].map(s => val("epistress", sc, s))), backgroundColor: css("--epi"), borderRadius: 4 },
                   { label: "EPI+", data: scs.flatMap(sc => map[0].map(s => val("epiplus", sc, s))), backgroundColor: css("--plus"), borderRadius: 4 }] },
        options: chartOpts({ y: m === "violation_rate" ? "episodes with a collision" : "final distance to goal", yMin: 0 }) });
      $("#plus-notes").innerHTML = { shield: `<span class="tag">U3 · shield</span><span class="k">The clear win</span><p class="d">The same trained policies with the execution-time CBF shield on. It cuts collisions where EPI is unsafe (Target, Corridor) and leaves the distance to goal unchanged.</p>`,
        spawn: `<span class="tag">U4 · dynamic scenes</span><span class="k">New obstacles</span><p class="d">An obstacle appears on an agent's path mid-episode. EPI's observation has no slot for it. EPI+ sees it, and with the shield it stays far below EPI on Target and Corridor.</p>`,
        noise: `<span class="tag">U1 · ensemble</span><span class="k">Did not fix noise</span><p class="d">Process noise at test time (paper App. D.2). Both methods collide in most episodes at σ ≥ 0.6 on Formation and Corridor. U1 did not solve this in our budget.</p>`,
        dt: `<span class="tag">U2 · Δt-consistent critic</span><span class="k">Read with care</span><p class="d">Fixed decision interval for the same 5 s. Starts are fixed and the policy is deterministic, so each bar is one repeated episode per seed (0, 1/3, 2/3 or 3/3 seeds colliding).</p>` }[v];
    };
    view.onchange = draw; met.onchange = draw; onShow("stress", draw);
  }

  /* ---------- contribution slide: shield numbers from the results */
  if ($("#imp-shield")) {
    const v = (sc, st) => grp("epistress", sc)?.stress?.[st]?.violation_rate?.mean;
    if (v("target", "standard") != null) {
      $("#imp-shield").textContent = `${pct(v("target", "standard"))} → ${pct(v("target", "shield"))}`;
      $("#imp-shield-d").innerHTML = `Collisions on <b>Target</b>, where EPI is least safe. Corridor: <b>${pct(v("corridor", "standard"))} → ${pct(v("corridor", "shield"))}</b>. With a tower dropped mid-episode: Target <b>${pct(v("target", "spawn"))} → ${pct(v("target", "spawn_shield"))}</b>, Corridor <b>${pct(v("corridor", "spawn"))} → ${pct(v("corridor", "spawn_shield"))}</b>. Distance to goal unchanged.`;
    } else $("#imp-shield-d").innerHTML = pendingHTML("The shield results");
  }

  /* ---------- per-upgrade ablation table */
  if ($("#ablation")) {
    const ks = [["up_epi", "EPI (all switches off)"], ["up_u1", "+ U1 ensemble"], ["up_u2", "+ U2 discrete residual"], ["up_u4", "+ U4 dynamic scenes"], ["up_plus", "EPI+ (all four)"]];
    const have = ks.filter(([k]) => grp(k, "formation"));
    if (!have.length) $("#ablation").innerHTML = pendingHTML("The per-upgrade runs");
    else {
      const b = grp("up_epi", "formation");
      const cell = (g, v, base, d, p) => { const s = p ? pct(v) : fmt(v, d); if (!base || g === b) return s; const worse = v > base * 1.15 + (p ? 0.02 : 0.005); return `<span class="${worse ? "lose" : ""}">${s}</span>`; };
      $("#ablation").innerHTML = `<table class="tbl"><tr><th>Variant (Formation, 10k episodes)</th><th class="num">Seeds</th><th class="num">Final distance ↓</th><th class="num">Collisions ↓</th><th class="num">Collisions, obstacle spawned</th><th class="num">With shield</th></tr>
        ${have.map(([k, n]) => { const g = grp(k, "formation"), s = g.stress || {};
          return `<tr><td>${n}</td><td class="num">${g.seeds.length}</td><td class="num">${cell(g, g.final_dist.mean, b?.final_dist.mean, 3)}</td><td class="num">${cell(g, g.violation_rate.mean, b?.violation_rate.mean, 0, true)}</td>
            <td class="num">${pct(s.spawn?.violation_rate?.mean)}</td><td class="num">${pct(s.shield?.violation_rate?.mean)}</td></tr>`; }).join("")}</table>`;
    }
  }

  /* ---------- final comparison table */
  if ($("#final-table")) {
    const rows = SCS.filter(sc => grp("epistress", sc) && grp("epiplus", sc));
    if (!rows.length) $("#final-table").innerHTML = pendingHTML("The headline numbers");
    else {
      const v = (m, sc, st, k = "violation_rate") => grp(m, sc)?.stress?.[st]?.[k]?.mean;
      $("#final-table").innerHTML = `<table class="tbl"><tr><th>Scenario</th><th class="num">EPI</th><th class="num">EPI + shield (final)</th><th class="num">all 4 upgrades</th><th class="num">EPI, tower dropped</th><th class="num">EPI + shield, tower dropped</th><th class="num">Distance EPI / + shield</th></tr>
        ${rows.map(sc => { const cells = [v("epistress", sc, "standard"), v("epistress", sc, "shield"), v("epiplus", sc, "shield")], lo = Math.min(...cells);
          return `<tr><td>${sc}</td>${cells.map(x => `<td class="num ${x === lo ? "win" : ""}">${pct(x)}</td>`).join("")}<td class="num">${pct(v("epistress", sc, "spawn"))}</td><td class="num win">${pct(v("epistress", sc, "spawn_shield"))}</td>
          <td class="num">${fmt(v("epistress", sc, "standard", "final_dist"), 3)} / ${fmt(v("epistress", sc, "shield", "final_dist"), 3)}</td></tr>`; }).join("")}</table>
        <p class="xs" style="margin-top:10px">Share of 100 held-out episodes with any collision, mean over 3 seeds. Lowest in each row in violet.</p>`;
    }
  }

  /* ---------- sandbox: EPI vs EPI+ as 3D drones, same seed, same dropped towers */
  if ($("#sb-left")) {
    const L = $("#sb-left"), R = $("#sb-right"), sel = $("#sb-scen");
    const scs = SCS.filter(sc => polKey("epi", sc) && polKey("epiplus", sc));
    sel.innerHTML = (scs.length ? scs : ["formation"]).map(s => `<option>${s}</option>`).join("");
    const parts = Object.entries(parity).map(([k, e]) => `${k} ${isFinite(e) ? e.toExponential(0) : "n/a"}`);
    $("#sb-parity").textContent = parts.length ? `Same networks as PyTorch (max difference on exported test vectors): ${parts.join(" · ")}` : "Policy weights not embedded: both sides run a goal-seeking stand-in.";
    let st, playing = true, seed = 5, acc = 0;
    const drop = c => { if (st.L.env.pos.some((p, i) => Math.hypot(p[0] - c[0], p[1] - c[1]) < 0.07 + st.L.env.radii[i] + 0.02)) return;
      st.L.env.addObstacle(c, 0.07); st.R.env.addObstacle(c, 0.07); };
    const vL = use3D ? Drones3D.View(L, { color: "--epi", onDrop: drop, radius: 2.45, phi: 0.88 }) : null;
    const vR = use3D ? Drones3D.View(R, { color: "--plus", onDrop: drop, radius: 2.45, phi: 0.88 }) : null;
    if (!use3D) for (const c of [L, R]) c.addEventListener("click", e => drop(toWorld(c, e)));
    function mk() { const sc = sel.value, pe = polKey("epi", sc), pp = $("#sb-rightpol").value === "plus" ? polKey("epiplus", sc) : pe, noise = +$("#sb-noise").value;
      const side = (p, om) => ({ env: new SIM.Env(sc, { obsMode: p ? p.obs_mode : om, noise, seed }), trails: [], hits: 0, hitNow: [], dist: 0, n: 0, shield: [], fixes: 0 });
      st = { sc, pe, pp, steps: 0, L: side(pe, "official"), R: side(pp, pp === pe ? "official" : "knn") }; acc = 0;
      $("#sb-right-title").textContent = pp === pe ? "EPI + our shield (final)" : "All four upgrades (EPI+)";
      for (const s of [st.L, st.R]) s.trails = s.env.pos.map(p => [p.slice()]);
      vL && vL.sync(st.L.env, { trails: st.L.trails, snap: true, rebuild: true }); vR && vR.sync(st.R.env, { trails: st.R.trails, snap: true, rebuild: true }); }
    function stepSide(s, pol, useShield, dt) { let a = pol ? SIM.policyAct(pol, s.env.observations(), dt) : goalSeek(s.env);
      s.shield = s.env.pos.map(() => false);
      if (useShield) { const before = a.map(x => x.slice()), r = SIM.shield(s.env, a); a = r.actions; s.fixes += r.active;
        s.shield = a.map((x, i) => Math.abs(x[0] - before[i][0]) + Math.abs(x[1] - before[i][1]) > 1e-9); }
      const r = s.env.step(a, dt); s.hitNow = r.collided; s.hits += r.collided.filter(Boolean).length; s.dist += r.dist.reduce((x, y) => x + y, 0) / r.dist.length; s.n++;
      s.env.pos.forEach((p, i) => { s.trails[i].push(p.slice()); if (s.trails[i].length > 90) s.trails[i].shift(); }); }
    const statHTML = (s, lab, val) => `<div class="stat ${s.hits ? "alert" : "ok"}"><b>${s.hits}</b><span>collision steps</span></div>
      <div class="stat"><b>${fmt(s.n ? s.dist / s.n : 0, 2)}</b><span>mean distance</span></div><div class="stat"><b>${fmt(s.env.t, 1)}s</b><span>time</span></div>
      <div class="stat"><b>${val}</b><span>${lab}</span></div>`;
    let lastStats = 0;
    rafLoop(rdt => { if (!DECK.isCur(L)) return; const dt = +$("#sb-dt").value;
      if (playing) { acc += rdt; while (acc >= dt) { acc -= dt;
        if ($("#sb-auto").checked && st.steps === 12) { const r = SIM.rng(seed + 15), i = Math.floor(r.u() * st.L.env.n), p = st.L.env.pos[i], g = st.L.env.goals()[i]; drop([p[0] + 0.5 * (g[0] - p[0]), p[1] + 0.5 * (g[1] - p[1])]); }
        stepSide(st.L, st.pe, false, dt); stepSide(st.R, st.pp, $("#sb-shield").checked, dt); st.steps++;
        if (st.L.env.t > 7) { seed++; mk(); } } }
      if (use3D) { vL.sync(st.L.env, { trails: st.L.trails, hit: st.L.hitNow }); vR.sync(st.R.env, { trails: st.R.trails, hit: st.R.hitNow, shielded: st.R.shield }); vL.render(); vR.render(); }
      else { drawScene(L, st.L.env, { color: css("--epi"), trails: st.L.trails, hit: st.L.hitNow }); drawScene(R, st.R.env, { color: css("--plus"), trails: st.R.trails, hit: st.R.hitNow, shielded: st.R.shield }); }
      const now = performance.now(); if (now - lastStats > 150) { lastStats = now;
        $("#sb-left-stats").innerHTML = statHTML(st.L, "towers dropped", st.L.env.obstacles.length - st.L.env.sc.obs.length);
        $("#sb-right-stats").innerHTML = statHTML(st.R, "shield corrections", st.R.fixes);
        $("#sb-left-hud").textContent = st.pe ? `trained EPI · ${st.pe.run}` : "stand-in"; $("#sb-right-hud").textContent = st.pp ? `trained policy · ${st.pp.run}` : "stand-in + shield"; } });
    $("#sb-play").onclick = () => { playing = !playing; $("#sb-play").textContent = playing ? "Pause" : "Play"; };
    $("#sb-reset").onclick = mk; sel.onchange = mk; $("#sb-rightpol").onchange = mk;
    $("#sb-noise").oninput = () => { $("#sb-noise-out").textContent = (+$("#sb-noise").value).toFixed(2); mk(); };
    $("#sb-dt").oninput = () => { $("#sb-dt-out").textContent = (+$("#sb-dt").value).toFixed(2); };
    $("#sb-dt-out").textContent = "0.10"; $("#sb-noise-out").textContent = "0.00";
    mk();
  }

  /* ---------- automated demo: scripted scenes with subtitles (and optional voice) */
  if ($("#tour")) {
    const sec = $("#tour"), views = $("#tour-views"), sub = $("#tour-sub");
    const polE = polKey("epi", "formation"), polP = polKey("paper", "formation");
    const sv = (sc, st) => grp("epistress", sc)?.stress?.[st]?.violation_rate?.mean;
    const vL = use3D ? Drones3D.View($("#tour-left"), { color: "--epi", radius: 2.35, phi: 0.86 }) : null;
    const vR = use3D ? Drones3D.View($("#tour-right"), { color: "--plus", radius: 2.35, phi: 0.86 }) : null;
    const side = (pol, shield, color, label) => { const env = new SIM.Env("formation", { obsMode: pol ? pol.obs_mode : "official", seed: 3 });
      return { env, pol, shield, color, label, trails: env.pos.map(p => [p.slice()]), hit: [], hits: 0, fixes: 0, shielded: [] }; };
    const dropMid = () => { const e = S.L.env, p = e.pos[0], g = e.goals()[0], c = [p[0] + 0.8 * (g[0] - p[0]), p[1] + 0.8 * (g[1] - p[1])];
      for (const s of [S.L, S.R]) if (s) s.env.addObstacle(c, 0.07); };
    const cards = (items) => `<div class="grid3">${items.map(([tag, big, d], i) => `<div class="card rise" style="--i:${i}"><span class="tag">${tag}</span><span class="big grad" style="font-size:72px">${big}</span><span class="d">${d}</span></div>`).join("")}</div>`;
    const SCENES = [
      { ch: "The task", title: "Three drones, two towers, one formation", single: true, dur: 11,
        setup: () => ({ L: side(polE, false, "--epi", "Trained policy (EPI with our fixes)") }),
        subs: [[0, "Three drones must reach a triangle formation without hitting the towers or each other."],
               [5.5, "Each drone is a neural network. It sees only its own sensors and decides on its own."]] },
      { ch: "Continuous time", title: "Decisions at irregular moments", single: true, dur: 10, jitter: true,
        setup: () => ({ L: side(polE, false, "--epi", "Same policy, random decision intervals Δt") }),
        subs: [[0, "Real robots do not act on a fixed clock. Here every decision comes after a random interval Δt."],
               [5, "The method works in continuous time: Δt is an input to every network, so one policy handles any rhythm."]] },
      { ch: "Our fixes", title: "The paper's method vs our fixed version", dur: 13,
        setup: () => ({ L: side(polP, false, "--bad", "Paper's method, as published"), R: side(polE, false, "--epi", "With our fixes F6 + F7") }),
        subs: [[0, "Left: the paper's method exactly as published, trained the same way. It did not learn: 90% of test episodes had a collision."],
               [6.5, "Right: the same method with our two fixes — critics that see the full state, and a time-left input. It flies cleanly to formation."]] },
      { ch: "Our shield", title: "A tower appears mid-flight", dur: 10, events: [[0.15, dropMid]],
        setup: () => ({ L: side(polE, false, "--epi", "EPI, no shield"), R: side(polE, true, "--plus", "EPI + our safety shield") }),
        subs: [[0, "Now we drop a new tower into a drone's path in the middle of the episode."],
               [2.5, "Left: the policy was trained on fixed layouts, so the new tower is invisible to it. It flies straight into it."],
               [6, "Right: our shield checks every action against a second-order safety barrier and steers around the tower."]] },
      { ch: "Results", title: "Measured on 100 held-out episodes per seed", dur: 12, keep: true,
        overlay: () => cards([["Target scenario", `${pct(sv("target", "standard"))} → ${pct(sv("target", "shield"))}`, "episodes with a collision, without and with our shield"],
                              ["Corridor scenario", `${pct(sv("corridor", "standard"))} → ${pct(sv("corridor", "shield"))}`, "episodes with a collision, without and with our shield"],
                              ["Tower dropped, Target", `${pct(sv("target", "spawn"))} → ${pct(sv("target", "spawn_shield"))}`, "and the distance to the goal does not change"]]),
        subs: [[0, "On the scenarios where the policy is still unsafe, the shield cuts collisions by more than half."],
               [6, "It costs nothing in task performance: the drones end just as close to their goals."]] },
      { ch: "Honest results", title: "What did not work", dur: 9, keep: true,
        overlay: () => cards([["U1 · ensemble model", "worse", "more collisions on its own"], ["U2 · discrete residual", "worse", "drones ended farther from the goal"],
                              ["Our report", "negative", "kept out of the final method, shown in full"]]),
        subs: [[0, "We also tried two learning upgrades, U1 and U2. Both made results worse, so we report them as negative results."]] },
      { ch: "Summary", title: "Final method: EPI + our fixes + the shield", single: true, dur: 11,
        setup: () => ({ L: side(polE, true, "--plus", "Final method: EPI + fixes + shield") }),
        subs: [[0, "Our final method: the paper's EPI, our fixes F6 and F7, and the safety shield."],
               [5.5, "Every number comes from 63 automated tests and about 50 training runs on Kaggle. Thank you."]] },
    ];
    let S = {}, si = 0, t = 0, acc = 0, playing = true, voice = false, lastSub = "", dtNow = 0.1, rng = SIM.rng(9);
    $("#tour-steps").innerHTML = SCENES.map(s => `<div class="step" title="${s.ch}"><i></i></div>`).join("");
    const say = txt => { if (!voice || !("speechSynthesis" in window)) return; try { speechSynthesis.cancel(); const u = new SpeechSynthesisUtterance(txt); u.rate = 1.02; speechSynthesis.speak(u); } catch (e) { /* no voice */ } };
    function enter(k) {
      si = k; t = 0; acc = 0; const sc = SCENES[si]; lastSub = "";
      if (!sc.keep) { S = sc.setup(); }
      views.classList.toggle("single", !!sc.single || !S.R);
      $("#tour-chapter").textContent = `${si + 1} / ${SCENES.length} · ${sc.ch}`; $("#tour-title").textContent = sc.title;
      const ov = $("#tour-overlay"); if (sc.overlay) { ov.innerHTML = sc.overlay(); ov.hidden = false; } else ov.hidden = true;
      for (const [v, s] of [[vL, S.L], [vR, S.R]]) if (v && s) { v.setColor(s.color); v.sync(s.env, { trails: s.trails, snap: true, rebuild: true }); }
      $$(".step i", $("#tour-steps")).forEach((b, j) => { b.style.width = j < si ? "100%" : "0"; });
    }
    function stepSide(s, dt) { if (!s) return; let a = s.pol ? SIM.policyAct(s.pol, s.env.observations(), dt) : goalSeek(s.env); s.shielded = s.env.pos.map(() => false);
      if (s.shield) { const b = a.map(x => x.slice()), r = SIM.shield(s.env, a); a = r.actions; s.fixes += r.active; s.shielded = a.map((x, i) => Math.abs(x[0] - b[i][0]) + Math.abs(x[1] - b[i][1]) > 1e-9); }
      const r = s.env.step(a, dt); s.hit = r.collided; s.hits += r.collided.filter(Boolean).length;
      s.env.pos.forEach((p, i) => { s.trails[i].push(p.slice()); if (s.trails[i].length > 90) s.trails[i].shift(); }); }
    const statTxt = s => s ? (s.hits ? `<span>${s.hits} collision steps</span>` : `<span>no collisions</span>`) + (s.shield ? ` · ${s.fixes} shield corrections` : "") : "";
    rafLoop(rdt => { if (!DECK.isCur(sec)) return; const sc = SCENES[si];
      if (playing) { t += rdt; acc += rdt;
        while (acc >= dtNow) { acc -= dtNow; stepSide(S.L, dtNow); stepSide(S.R, dtNow);
          if (S.L && S.L.env.t > 9.8) for (const s of [S.L, S.R]) if (s) { const e = new SIM.Env("formation", { obsMode: s.pol ? s.pol.obs_mode : "official", seed: 3 }); Object.assign(s, { env: e, trails: e.pos.map(p => [p.slice()]), hits: 0, fixes: 0 }); }
          dtNow = sc.jitter ? Math.max(0.02, Math.min(0.25, 0.1 * -Math.log(1 - rng.u() * 0.999))) : 0.1; }
        (sc.events || []).forEach(ev => { if (!ev.done && t >= ev[0]) { ev.done = true; ev[1](); } });
        const cur = [...sc.subs].reverse().find(([s0]) => t >= s0); if (cur && cur[1] !== lastSub) { lastSub = cur[1]; sub.textContent = lastSub; say(lastSub); }
        $$(".step i", $("#tour-steps"))[si].style.width = `${Math.min(100, t / sc.dur * 100)}%`;
        if (t >= sc.dur) { (sc.events || []).forEach(ev => ev.done = false); if (si < SCENES.length - 1) enter(si + 1); else { playing = false; $("#tour-play").textContent = "Replay"; } } }
      for (const [v, s, hud, st] of [[vL, S.L, "#tour-left-hud", "#tour-left-stat"], [vR, S.R, "#tour-right-hud", "#tour-right-stat"]]) {
        if (!s) continue; $(hud).textContent = s.label + (sc.jitter ? ` · Δt = ${dtNow.toFixed(2)} s` : ""); const el = $(st); el.innerHTML = statTxt(s); el.className = `tour-stat ${s.hits ? "bad" : "ok"}`;
        if (v) { v.sync(s.env, { trails: s.trails, hit: s.hit, shielded: s.shielded }); v.render(); } }
    });
    $("#tour-play").onclick = () => { if (!playing && si === SCENES.length - 1 && t >= SCENES[si].dur) { enter(0); playing = true; } else playing = !playing;
      $("#tour-play").textContent = playing ? "Pause" : "Play"; if (!playing && "speechSynthesis" in window) speechSynthesis.cancel(); };
    $("#tour-restart").onclick = () => { SCENES.forEach(s => (s.events || []).forEach(ev => ev.done = false)); enter(0); playing = true; $("#tour-play").textContent = "Pause"; };
    $("#tour-voice").onclick = () => { voice = !voice; $("#tour-voice").textContent = `Voice: ${voice ? "on" : "off"}`; $("#tour-voice").setAttribute("aria-pressed", String(voice)); if (voice) say(lastSub); else if ("speechSynthesis" in window) speechSynthesis.cancel(); };
    enter(0);
  }

  /* ---------- live page: state streamed from scripts/live_server.py (real PyTorch + shield) */
  if ($("#live")) {
    const sec = $("#live"); let last = null, ok = false, busy = false;
    const post = body => fetch("/api/cmd", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }).catch(() => {});
    const asEnv = (s, scen) => ({ name: scen, n: s.n, t: s.t, pos: s.pos, vel: s.vel, radii: s.radii, obstacles: s.obstacles, obsR: s.obsR,
      spawned: s.obstacles.map((_, k) => k >= s.m0), sc: { nearest: false, obs: s.obstacles.slice(0, s.m0) }, goals: () => s.goals });
    const drop = w => post({ action: "drop", x: w[0], y: w[1] });
    const vL = use3D ? Drones3D.View($("#live-left"), { color: "--epi", onDrop: drop, radius: 2.45, phi: 0.88 }) : null;
    const vR = use3D ? Drones3D.View($("#live-right"), { color: "--plus", onDrop: drop, radius: 2.45, phi: 0.88 }) : null;
    let rightKind = "";
    const stat = (s, lab, val) => `<div class="stat ${s.hits ? "alert" : "ok"}"><b>${s.hits}</b><span>collision steps</span></div>
      <div class="stat"><b>${s.t.toFixed(1)}s</b><span>time</span></div><div class="stat"><b>${s.ms.toFixed(1)} ms</b><span>Python step</span></div>
      <div class="stat"><b>${val}</b><span>${lab}</span></div>`;
    async function poll() {
      if (!busy && DECK.isCur(sec)) { busy = true;
        try { const r = await fetch("/api/state", { cache: "no-store" }); if (!r.ok) throw 0; last = await r.json(); ok = true; }
        catch (e) { ok = false; } busy = false; }
      setTimeout(poll, 60);
    }
    poll();
    rafLoop(() => { if (!DECK.isCur(sec)) return;
      $("#live-status").innerHTML = ok ? `<span class="dot c"></span>connected · Python, torch ${last.torch} · Δt ${last.dt.toFixed(2)} s` : `<span class="dot"></span>server not running`;
      $("#live-help").hidden = ok;
      if (!ok || !last) return;
      const kind = `${last.right}|${last.scenario}`;
      if (kind !== rightKind) { rightKind = kind; vR && vR.setColor(last.right === "paper" ? "--bad" : "--plus"); $("#live-scen").value = last.scenario; $("#live-rightpol").value = last.right; }
      for (const [v, s, side] of [[vL, last.L, "left"], [vR, last.R, "right"]]) {
        $(`#live-${side}-title`).textContent = s.label; $(`#live-${side}-run`).textContent = s.run ? `model: results/runs/${s.run}/model.pt` : "";
        $(`#live-${side}-stats`).innerHTML = stat(s, s.shield ? "shield corrections" : "towers dropped", s.shield ? s.fixes : s.obstacles.length - s.m0);
        if (v) { v.sync(asEnv(s, last.scenario), { trails: s.trails, hit: s.hit, shielded: s.shielded }); v.render(); } }
      $("#live-log").textContent = "Python server log\n" + last.log.slice(-2).join("\n");
      $("#live-play").textContent = last.playing ? "Pause" : "Play";
    });
    $("#live-play").onclick = () => last && post({ action: "play", value: !last.playing });
    $("#live-reset").onclick = () => post({ action: "reset" });
    $("#live-scen").onchange = e => post({ action: "scenario", value: e.target.value });
    $("#live-rightpol").onchange = e => post({ action: "right", value: e.target.value });
    $("#live-dt").oninput = e => { $("#live-dt-out").textContent = (+e.target.value).toFixed(2); post({ action: "dt", value: +e.target.value }); };
  }

  /* FAQ: only one answer open at a time */
  $$(".faq").forEach(f => f.addEventListener("toggle", e => { if (e.target.open) $$("details", f).forEach(d => { if (d !== e.target) d.open = false; }); }, true));
  DECK.start();
})();
