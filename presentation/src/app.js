/* Presentation logic: deck navigation, interactive figures, charts from real results,
   and the live split-screen sandbox. Data blocks are filled in by scripts/build_presentation.py. */
"use strict";
(() => {
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => [...r.querySelectorAll(s)];
  const readJSON = id => { try { const t = $(id).textContent.trim(); return t && !t.startsWith("/*") ? JSON.parse(t) : null; } catch (e) { return null; } };
  const RESULTS = readJSON("#data-results") || { groups: {} };
  const POLICIES = readJSON("#data-policies") || {};
  const TESTS = readJSON("#data-tests");
  const OSC = readJSON("#data-osc");
  const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
  const store = { get(k) { try { return localStorage.getItem(k); } catch (e) { return null; } },
                  set(k, v) { try { localStorage.setItem(k, v); } catch (e) { /* storage blocked */ } } };
  const fmt = (v, d = 2) => (v == null || isNaN(v)) ? "–" : Number(v).toFixed(d);

  /* ------------------------------------------------------------------ deck */
  const slides = $$(".slide");
  const MEMBERS = { 1: "Problem & theory", 2: "Algorithm", 3: "Environments", 4: "Tests & reproduction", 5: "EPI+ & live demo" };
  let cur = 0;
  const memberStart = {};
  const hooks = {};               // slide index -> function called when shown
  function show(i, push = true) {
    cur = Math.max(0, Math.min(slides.length - 1, i));
    slides.forEach((s, k) => s.classList.toggle("active", k === cur));
    const s = slides[cur], m = s.dataset.member;
    $("#member-chip").className = `chip m${m}`;
    $("#member-chip").innerHTML = `<span class="dot"></span>Member ${m} · ${MEMBERS[m]}`;
    $("#slide-title").textContent = s.dataset.title;
    $("#slide-count").textContent = `${cur + 1} / ${slides.length}`;
    $("#progress").style.width = `${(cur + 1) / slides.length * 100}%`;
    $("#notes-title").textContent = `Presenter notes · slide ${cur + 1}: ${s.dataset.title}`;
    $("#notes-body").textContent = $(".notes", s)?.textContent.trim() || "";
    if (!memberStart[m]) memberStart[m] = Date.now();
    if (push) try { history.replaceState(null, "", `#slide-${cur + 1}`); } catch (e) { /* hash blocked */ }
    (hooks[cur] || []).forEach(f => f());
    try { bc && bc.postMessage({ slide: cur }); } catch (e) { /* no channel */ }
  }
  const onShow = (sel, f) => { const i = slides.findIndex(s => s.dataset.title === sel); (hooks[i] = hooks[i] || []).push(f); };
  $("#prev").onclick = () => show(cur - 1);
  $("#next").onclick = () => show(cur + 1);
  const toggleNotes = () => { const d = $("#notes-drawer"); d.hidden = !d.hidden; $("#notes-btn").setAttribute("aria-pressed", String(!d.hidden)); };
  $("#notes-btn").onclick = toggleNotes;
  const toggleOverview = () => { const o = $("#overview"); o.hidden = !o.hidden; };
  $("#overview-btn").onclick = toggleOverview;
  $("#overview-grid").innerHTML = slides.map((s, k) =>
    `<button data-k="${k}"><span class="chip m${s.dataset.member}"><span class="dot"></span>Member ${s.dataset.member}</span><b>${k + 1}. ${s.dataset.title}</b></button>`).join("");
  $("#overview-grid").onclick = e => { const b = e.target.closest("button"); if (b) { toggleOverview(); show(+b.dataset.k); } };
  $("#theme-btn").onclick = () => {
    const root = document.documentElement, dark = matchMedia("(prefers-color-scheme: dark)").matches;
    const now = root.dataset.theme || (dark ? "dark" : "light");
    root.dataset.theme = now === "dark" ? "light" : "dark"; store.set("theme", root.dataset.theme);
    redrawAll();
  };
  if (store.get("theme")) document.documentElement.dataset.theme = store.get("theme");
  document.addEventListener("keydown", e => {
    if (e.target.matches("input, textarea, select")) return;
    if (["ArrowRight", "PageDown", " "].includes(e.key)) { e.preventDefault(); show(cur + 1); }
    else if (["ArrowLeft", "PageUp"].includes(e.key)) { e.preventDefault(); show(cur - 1); }
    else if (e.key === "n" || e.key === "N") toggleNotes();
    else if (e.key === "o" || e.key === "O") toggleOverview();
    else if (e.key === "Home") show(0); else if (e.key === "End") show(slides.length - 1);
  });
  let bc = null;
  try { bc = new BroadcastChannel("epiplus-deck"); bc.onmessage = e => { if (typeof e.data?.slide === "number" && e.data.slide !== cur) show(e.data.slide); }; } catch (e) { bc = null; }
  setInterval(() => { const m = slides[cur].dataset.member, t0 = memberStart[m]; if (!t0) return;
    const s = Math.floor((Date.now() - t0) / 1000); $("#timer").textContent = `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`; }, 1000);

  /* --------------------------------------------------------- canvas utils */
  function fitCanvas(c) {
    const r = c.getBoundingClientRect(), dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.round(r.width * dpr)), h = Math.max(1, Math.round(r.height * dpr));
    if (c.width !== w || c.height !== h) { c.width = w; c.height = h; }
    const ctx = c.getContext("2d"); ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, w: r.width, h: r.height };
  }
  function drawScene(c, env, o = {}) {
    const { ctx, w, h } = fitCanvas(c);
    const S = Math.min(w, h) / 2.12, cx = w / 2, cy = h / 2;
    const X = x => cx + x * S, Y = y => cy - y * S;
    ctx.fillStyle = css("--panel"); ctx.fillRect(0, 0, w, h);
    ctx.strokeStyle = css("--line"); ctx.lineWidth = 1;
    for (let g = -1; g <= 1.001; g += 0.25) { ctx.beginPath(); ctx.moveTo(X(g), Y(-1)); ctx.lineTo(X(g), Y(1)); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(X(-1), Y(g)); ctx.lineTo(X(1), Y(g)); ctx.stroke(); }
    ctx.strokeStyle = css("--muted"); ctx.strokeRect(X(-1), Y(1), 2 * S, 2 * S);
    env.obstacles.forEach((p, k) => {
      ctx.beginPath(); ctx.arc(X(p[0]), Y(p[1]), env.obsR[k] * S, 0, 7);
      ctx.fillStyle = env.spawned[k] ? css("--plus") : css("--muted"); ctx.globalAlpha = env.spawned[k] ? 0.35 : 0.28; ctx.fill(); ctx.globalAlpha = 1;
      ctx.strokeStyle = env.spawned[k] ? css("--plus") : css("--muted"); ctx.lineWidth = env.spawned[k] ? 2 : 1.2; ctx.stroke();
    });
    const goals = env.goals();
    (env.sc.nearest ? env.sc.goals : goals).forEach(g => { ctx.beginPath(); ctx.arc(X(g[0]), Y(g[1]), 6, 0, 7); ctx.strokeStyle = css("--safe"); ctx.lineWidth = 2; ctx.stroke();
      ctx.beginPath(); ctx.arc(X(g[0]), Y(g[1]), 2, 0, 7); ctx.fillStyle = css("--safe"); ctx.fill(); });
    const col = o.color || css("--epi");
    if (o.trails) o.trails.forEach(tr => { ctx.beginPath(); tr.forEach((p, k) => k ? ctx.lineTo(X(p[0]), Y(p[1])) : ctx.moveTo(X(p[0]), Y(p[1])));
      ctx.strokeStyle = col; ctx.globalAlpha = 0.45; ctx.lineWidth = 1.6; ctx.stroke(); ctx.globalAlpha = 1; });
    env.pos.forEach((p, i) => {
      const r = Math.max(env.radii[i] * S, 4);
      ctx.beginPath(); ctx.arc(X(p[0]), Y(p[1]), r, 0, 7); ctx.fillStyle = col; ctx.fill();
      if (o.hit && o.hit[i]) { ctx.beginPath(); ctx.arc(X(p[0]), Y(p[1]), r + 6, 0, 7); ctx.strokeStyle = css("--bad"); ctx.lineWidth = 2.5; ctx.stroke(); }
      if (o.shielded && o.shielded[i]) { ctx.beginPath(); ctx.arc(X(p[0]), Y(p[1]), r + 3, 0, 7); ctx.setLineDash([3, 3]); ctx.strokeStyle = css("--safe"); ctx.lineWidth = 1.5; ctx.stroke(); ctx.setLineDash([]); }
    });
    return { S, cx, cy };
  }
  const toWorld = (c, e) => { const r = c.getBoundingClientRect(), S = Math.min(r.width, r.height) / 2.12;
    return [(e.clientX - r.left - r.width / 2) / S, -(e.clientY - r.top - r.height / 2) / S]; };

  /* ------------------------------------------------------- policy helpers */
  const polKey = (tag, sc) => POLICIES[`${tag}_${sc}`];
  const parity = {};
  for (const [k, p] of Object.entries(POLICIES)) { try { parity[k] = SIM.parityError(p); } catch (e) { parity[k] = NaN; } }
  function goalSeek(env) {           // fallback only when no trained policy is embedded (marked in the HUD)
    const g = env.goals(); return env.pos.map((p, i) => { const d = [g[i][0] - p[0] - 0.5 * env.vel[i][0], g[i][1] - p[1] - 0.5 * env.vel[i][1]];
      const n = Math.hypot(...d) || 1; return [d[0] / n, d[1] / n].map(v => SIM.clip(v * 1.2, -1, 1)); });
  }

  /* --------------------------------------------------------------- hero */
  (() => {
    const c = $("#hero-canvas"); const sc = "formation";
    const pol = polKey("epiplus", sc) || polKey("epi", sc);
    $("#hero-hud").textContent = pol ? `Formation · trained ${pol.tag === "epiplus" ? "EPI+" : "EPI"} policy (seed ${pol.run.split("_s").pop()})` : "Formation · policy weights not embedded yet";
    let env = new SIM.Env(sc, { obsMode: pol ? pol.obs_mode : "official", seed: 3 }), trails = env.pos.map(p => [p.slice()]), steps = 0, hit = [];
    const shieldOn = pol && pol.tag === "epiplus";
    function tick() {
      if (slides[cur] === c.closest(".slide")) {
        const dt = 0.1, obs = env.observations();
        let a = pol ? SIM.policyAct(pol, obs, dt) : goalSeek(env);
        if (shieldOn) a = SIM.shield(env, a).actions;
        hit = env.step(a, dt).collided; env.pos.forEach((p, i) => { trails[i].push(p.slice()); if (trails[i].length > 60) trails[i].shift(); });
        if (++steps > 80) { env = new SIM.Env(sc, { obsMode: pol ? pol.obs_mode : "official", seed: 3 + steps }); trails = env.pos.map(p => [p.slice()]); steps = 0; }
        drawScene(c, env, { color: css(pol && pol.tag === "epiplus" ? "--plus" : "--epi"), trails, hit });
      }
      requestAnimationFrame(() => setTimeout(tick, 50));
    }
    tick();
  })();

  /* ------------------------------------------------------ epigraph plot */
  const epi = (() => {
    const c = $("#epi-plot"), zS = $("#z-slider"), pen = $("#show-penalty");
    const vret = x => 1.6 * Math.abs(x - 0.85) + 0.15;                      // cost-to-go, goal at x = 0.85
    const vcons = x => 0.9 * Math.exp(-((x + 0.1) ** 2) / 0.05) - 0.45;     // worst future gap, obstacle near x = -0.1
    function draw() {
      const z = +zS.value; $("#z-out").textContent = z.toFixed(2);
      const { ctx, w, h } = fitCanvas(c), pad = 34;
      const X = x => pad + (x + 1) / 2 * (w - 2 * pad), Y = y => h - pad - (y + 0.8) / 4.0 * (h - 2 * pad);
      ctx.fillStyle = css("--panel"); ctx.fillRect(0, 0, w, h);
      ctx.strokeStyle = css("--line"); ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(pad, Y(0)); ctx.lineTo(w - pad, Y(0)); ctx.stroke();
      ctx.fillStyle = css("--muted"); ctx.font = `11px ${css("--f-mono")}`; ctx.fillText("0", 8, Y(0) + 4); ctx.fillText("position along the path", w / 2 - 70, h - 8);
      // obstacle band
      ctx.fillStyle = css("--bad"); ctx.globalAlpha = 0.08; ctx.fillRect(X(-0.25), pad / 2, X(0.05) - X(-0.25), h - pad * 1.5); ctx.globalAlpha = 1;
      const line = (f, col, wdt = 2, dash = []) => { ctx.beginPath(); for (let i = 0; i <= 300; i++) { const x = -1 + 2 * i / 300; const y = f(x);
        i ? ctx.lineTo(X(x), Y(y)) : ctx.moveTo(X(x), Y(y)); } ctx.strokeStyle = col; ctx.lineWidth = wdt; ctx.setLineDash(dash); ctx.stroke(); ctx.setLineDash([]); };
      line(x => vret(x) - z, css("--epi"), 1.6, [5, 4]);
      line(vcons, css("--safe"), 1.6, [5, 4]);
      if (pen.checked) line(x => vret(x) + (x > -0.25 && x < 0.05 ? 2.2 : 0) - z, css("--bad"), 2);
      // epigraph with branch coloring
      for (let i = 0; i < 300; i++) { const x0 = -1 + 2 * i / 300, x1 = -1 + 2 * (i + 1) / 300;
        const f = x => Math.max(vcons(x), vret(x) - z), ret = vret(x0) - z > vcons(x0);
        ctx.beginPath(); ctx.moveTo(X(x0), Y(f(x0))); ctx.lineTo(X(x1), Y(f(x1))); ctx.strokeStyle = css("--plus"); ctx.lineWidth = ret ? 3.2 : 4.5; ctx.stroke(); }
      ctx.fillStyle = css("--muted"); ctx.fillText("obstacle", X(-0.22), pad / 2 + 10);
    }
    zS.oninput = draw; pen.onchange = draw; onShow("Epigraph form", draw);
    return { draw };
  })();

  /* ------------------------------------------------------- 3D surface */
  const surf = (() => {
    const box = $("#surf-box"), c = $("#surf-canvas");
    if (typeof THREE === "undefined") { $("#surf-hud").textContent = "3D library could not load (offline?)"; return { draw() {} }; }
    const renderer = new THREE.WebGLRenderer({ canvas: c, antialias: true, alpha: true });
    const scene = new THREE.Scene(), cam = new THREE.PerspectiveCamera(40, 16 / 9, 0.1, 50);
    let theta = 0.9, phi = 0.95, radius = 4.2, mode = "epi";
    const N = 90, geo = new THREE.PlaneGeometry(2, 2, N, N); geo.rotateX(-Math.PI / 2);
    const sc = SIM.SCEN.formation, goal = sc.goals[1], obs = sc.obs, R = sc.obsR, ra = sc.r;
    const val = (x, y) => {
      const dist = Math.hypot(x - goal[0], y - goal[1]);
      let worst = -Infinity; obs.forEach((o, k) => { worst = Math.max(worst, ra + R[k] - Math.hypot(x - o[0], y - o[1])); });
      if (mode === "pen") return 0.45 * dist + (worst > 0 ? 1.0 : 0);
      const vcons = 2.2 * worst + 0.25;                                       // smooth, rises toward obstacles
      return Math.max(0.45 * dist, vcons + 0.45 * dist * 0.4);
    };
    const mat = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.75, metalness: 0.05, side: THREE.DoubleSide, flatShading: false });
    const mesh = new THREE.Mesh(geo, mat); scene.add(mesh);
    const wire = new THREE.LineSegments(new THREE.WireframeGeometry(geo), new THREE.LineBasicMaterial({ transparent: true, opacity: 0.12 }));
    scene.add(wire);
    scene.add(new THREE.AmbientLight(0xffffff, 0.55)); const dl = new THREE.DirectionalLight(0xffffff, 0.8); dl.position.set(2, 4, 1); scene.add(dl);
    const goalM = new THREE.Mesh(new THREE.SphereGeometry(0.04, 16, 16), new THREE.MeshBasicMaterial()); scene.add(goalM);
    function rebuild() {
      const pos = geo.attributes.position, cols = new Float32Array(pos.count * 3);
      const lo = new THREE.Color(css("--epi")), hi = new THREE.Color(css("--plus")), wall = new THREE.Color(css("--bad"));
      for (let i = 0; i < pos.count; i++) { const x = pos.getX(i), y = -pos.getZ(i), v = val(x, y);
        pos.setY(i, v * 0.9); const t = Math.min(1, v / 1.2); const col = (mode === "pen" && v > 0.45 * Math.hypot(x - goal[0], y - goal[1]) + 0.5) ? wall : lo.clone().lerp(hi, t);
        cols.set([col.r, col.g, col.b], i * 3); }
      pos.needsUpdate = true; geo.setAttribute("color", new THREE.BufferAttribute(cols, 3)); geo.computeVertexNormals();
      wire.geometry.dispose(); wire.geometry = new THREE.WireframeGeometry(geo); wire.material.color = new THREE.Color(css("--ink"));
      goalM.material.color = new THREE.Color(css("--safe")); goalM.position.set(goal[0], val(goal[0], goal[1]) * 0.9 + 0.05, -goal[1]);
      $("#surf-hud").textContent = mode === "epi" ? "epigraph value Ṽ (smooth)" : "penalty value (walls at obstacles)";
      draw();
    }
    function draw() {
      const r = box.getBoundingClientRect(); renderer.setPixelRatio(Math.min(devicePixelRatio || 1, 2)); renderer.setSize(r.width, r.height, false);
      cam.aspect = r.width / Math.max(1, r.height); cam.updateProjectionMatrix();
      cam.position.set(radius * Math.sin(phi) * Math.cos(theta), radius * Math.cos(phi), radius * Math.sin(phi) * Math.sin(theta)); cam.lookAt(0, 0.3, 0);
      renderer.render(scene, cam);
    }
    let drag = null;
    c.addEventListener("pointerdown", e => { drag = [e.clientX, e.clientY]; c.setPointerCapture(e.pointerId); });
    c.addEventListener("pointermove", e => { if (!drag) return; theta += (e.clientX - drag[0]) * 0.01; phi = Math.max(0.2, Math.min(1.45, phi - (e.clientY - drag[1]) * 0.01)); drag = [e.clientX, e.clientY]; draw(); });
    c.addEventListener("pointerup", () => drag = null);
    c.addEventListener("wheel", e => { e.preventDefault(); radius = Math.max(2.4, Math.min(7, radius + e.deltaY * 0.003)); draw(); }, { passive: false });
    $("#surf-epi").onclick = () => { mode = "epi"; $("#surf-epi").classList.add("on"); $("#surf-pen").classList.remove("on"); rebuild(); };
    $("#surf-pen").onclick = () => { mode = "pen"; $("#surf-pen").classList.add("on"); $("#surf-epi").classList.remove("on"); rebuild(); };
    let auto = true; c.addEventListener("pointerdown", () => auto = false);
    (function spin() { if (auto && slides[cur] === box.closest(".slide")) { theta += 0.003; draw(); } requestAnimationFrame(spin); })();
    onShow("Value landscape in 3D", rebuild);
    return { draw: rebuild };
  })();

  /* --------------------------------------------------------- pipeline */
  (() => {
    const svg = $("#pipeline");
    const nodes = [
      { id: "roll", x: 10, y: 120, t: "Rollout", s: "50 steps, irregular Δt", d: `<h3>Data collection</h3><p class="small">Each agent acts from its own observation and Δt; the environment integrates the continuous-time physics for that Δt. One episode of 50 decisions (T = 5 s) is one batch.</p><div class="eq"><math display="block"><msub><mi>u</mi><mi>i</mi></msub><mo>∼</mo><msub><mi>π</mi><msub><mi>θ</mi><mi>i</mi></msub></msub><mo>(</mo><mo>·</mo><mo>|</mo><msub><mi>o</mi><mi>i</mi></msub><mo>,</mo><mi>Δ</mi><msub><mi>t</mi><mi>k</mi></msub><mo>)</mo></math></div>` },
      { id: "outer", x: 165, y: 40, t: "Outer step", s: "z* (Eq. 8)", d: `<h3>Outer optimization</h3><p class="small">For every state, the smallest budget z that keeps the epigraph value non-positive. Feasible states give z* = V<sub>ret</sub>; infeasible ones sit at z<sub>max</sub>. Networks stay z-independent, so execution needs no root-finding.</p>` },
      { id: "model", x: 165, y: 200, t: "Models", s: "f, l, c (Eq. 17)", d: `<h3>Dynamics and cost models</h3><p class="small">Supervised regression on observed transitions, from a replay buffer (F6). The actor plans through these models, so their action Jacobians must be right.</p><div class="eq"><math display="block"><msub><mi>L</mi><mtext>dyn</mtext></msub><mo>=</mo><msup><mrow><mo>‖</mo><msub><mi>f</mi><mi>ξ</mi></msub><mo>(</mo><mi>x</mi><mo>,</mo><mi>u</mi><mo>,</mo><mi>Δ</mi><mi>t</mi><mo>)</mo><mo>−</mo><msup><mi>x</mi><mo>′</mo></msup><mo>‖</mo></mrow><mn>2</mn></msup></math></div>` },
      { id: "critic", x: 360, y: 120, t: "Critic", s: "res + tgt + VGI", d: `<h3>Inner optimization</h3><p class="small">Return and constraint critics trained jointly with three losses: HJB residual (Eq. 10), rollout target (Eq. 11), value-gradient iteration (Eq. 12). The constraint critic gets 10 extra regression steps per update.</p>` },
      { id: "actor", x: 560, y: 120, t: "Actor", s: "Hamiltonian (Eq. 18)", d: `<h3>Actor update</h3><p class="small">Each agent's policy minimizes the epigraph Hamiltonian evaluated with the learned dynamics and cost models, using the critic's state gradient as the costate. Our oracle test (F7) showed this step works when the critic gradient is right.</p>` },
    ];
    const W = 170, H = 62;
    const edges = [["roll", "outer"], ["roll", "model"], ["outer", "critic"], ["model", "critic"], ["critic", "actor"], ["model", "actor"]];
    const byId = Object.fromEntries(nodes.map(n => [n.id, n]));
    let html = `<defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="currentColor" style="color:var(--muted)"/></marker></defs>`;
    edges.forEach(([a, b]) => { const A = byId[a], B = byId[b]; html += `<path class="edge" d="M${A.x + W - 4},${A.y + H / 2} C${A.x + W + 40},${A.y + H / 2} ${B.x - 40},${B.y + H / 2} ${B.x},${B.y + H / 2}"/>`; });
    html += `<path class="edge" d="M${byId.actor.x + W / 2},${byId.actor.y + H} C${byId.actor.x + W / 2},290 ${byId.roll.x + W / 2},290 ${byId.roll.x + W / 2},${byId.roll.y + H + 4}"/><text class="lbl" x="300" y="284">next episode with the updated policy</text>`;
    nodes.forEach(n => { html += `<g class="node" data-id="${n.id}" tabindex="0" role="button"><rect x="${n.x}" y="${n.y}" width="${W - 20}" height="${H}" rx="9"/><text x="${n.x + 12}" y="${n.y + 26}">${n.t}</text><text class="sub" x="${n.x + 12}" y="${n.y + 45}">${n.s}</text></g>`; });
    svg.innerHTML = html;
    const pick = id => { $$(".node", svg).forEach(g => g.classList.toggle("sel", g.dataset.id === id)); $("#pipe-detail").innerHTML = byId[id].d; };
    svg.addEventListener("click", e => { const g = e.target.closest(".node"); if (g) pick(g.dataset.id); });
    svg.addEventListener("keydown", e => { const g = e.target.closest(".node"); if (g && (e.key === "Enter" || e.key === " ")) { e.preventDefault(); pick(g.dataset.id); } });
    pick("critic");
  })();

  /* ----------------------------------------------- scenarios + dt hist */
  let dtChart = null;
  (() => {
    const c = $("#scen-canvas"), sel = $("#scen-pick");
    const draw = () => drawScene(c, new SIM.Env(sel.value, { seed: 2 }), {});
    sel.onchange = draw; onShow("Environments", () => { draw(); drawDt(); });
    const r = SIM.rng(11);
    function drawDt() {
      if (typeof Chart === "undefined") return;
      const dts = SIM.dirichletDts(r, 50, 5.0), edges = Array.from({ length: 13 }, (_, k) => k * 0.03), cnt = new Array(12).fill(0);
      dts.forEach(d => { const k = Math.min(11, Math.floor(d / 0.03)); cnt[k]++; });
      const data = { labels: edges.slice(0, 12).map(e => e.toFixed(2)), datasets: [{ data: cnt, backgroundColor: css("--m3"), borderRadius: 3 }] };
      if (dtChart) { dtChart.data = data; dtChart.update(); return; }
      dtChart = new Chart($("#dt-hist"), { type: "bar", data, options: chartOpts({ x: "Δt (s)", y: "count", legend: false }) });
    }
    $("#dt-resample").onclick = drawDt;
  })();

  /* ---------------------------------------------------------- charts */
  function chartOpts({ x, y, legend = true, yMin, yMax }) {
    const ink = css("--muted"), grid = css("--line");
    return { responsive: true, maintainAspectRatio: false, animation: false,
      plugins: { legend: { display: legend, labels: { color: css("--ink"), boxWidth: 14, font: { family: css("--f-body") } } },
        tooltip: { callbacks: {} } },
      scales: { x: { title: { display: !!x, text: x, color: ink }, ticks: { color: ink, maxTicksLimit: 8 }, grid: { color: grid } },
        y: { title: { display: !!y, text: y, color: ink }, ticks: { color: ink }, grid: { color: grid }, min: yMin, max: yMax } } };
  }
  const METHOD = { epi: ["EPI (ours, reproduced)", "--epi"], noepi: ["w/o epigraph (penalty)", "--muted"], mappolag: ["MAPPO-Lagrangian", "--m2"],
    epiplus: ["EPI+ (ours)", "--plus"], epistress: ["EPI", "--epi"] };
  const G = RESULTS.groups || {};
  const grp = (m, sc) => G[`${m}|${sc}`];
  const pendingHTML = (what) => `<div class="pending"><strong>Results are still training</strong><span class="small">${what} are trained on Kaggle (3 seeds each). This panel fills in automatically when the page is rebuilt with the finished runs.</span></div>`;

  /* --- oscillator */
  let oscChart = null;
  (() => {
    const ids = ["osc-gap", "osc-v1", "osc-v2"];
    function run() {
      ids.forEach(id => $(`#${id}-out`).textContent = (+$(`#${id}`).value).toFixed(2));
      if (!OSC || typeof Chart === "undefined") return;
      const gap = +$("#osc-gap").value, v1 = +$("#osc-v1").value, v2 = +$("#osc-v2").value;
      const sim = mode => { let x = [0.5 - gap, v1, 0.5, v2]; const out = [x[0] - x[2]];
        for (let k = 0; k < 30; k++) { const { u } = SIM.oscControl(x, OSC.K, mode, 5); x = SIM.oscStep(x, u, 0.05); out.push(x[0] - x[2]); } return out; };
      const t = Array.from({ length: 31 }, (_, k) => (k * 0.05).toFixed(2));
      const data = { labels: t, datasets: [
        { label: "paper first-order CBF", data: sim("first_order"), borderColor: css("--bad"), pointRadius: 0, borderWidth: 2 },
        { label: "our high-order CBF", data: sim("hocbf"), borderColor: css("--safe"), pointRadius: 0, borderWidth: 2 },
        { label: "limit 0.02", data: t.map(() => 0.02), borderColor: css("--muted"), borderDash: [5, 4], pointRadius: 0, borderWidth: 1.2 }] };
      if (oscChart) { oscChart.data = data; oscChart.update(); }
      else oscChart = new Chart($("#osc-plot"), { type: "line", data, options: chartOpts({ x: "time (s)", y: "x₁ − x₂", legend: false }) });
    }
    ids.forEach(id => $(`#${id}`).oninput = run); onShow("Oscillator ground truth", run); run();
  })();

  /* --- tests */
  (() => {
    const list = $("#testlist"), f = $("#test-filter");
    if (!TESTS || !TESTS.cases) { list.innerHTML = pendingHTML("The pytest report"); return; }
    const pass = TESTS.cases.filter(t => t.status === "pass").length;
    $("#test-summary").textContent = `${pass} / ${TESTS.cases.length} passed · ${TESTS.time}s`;
    $("#test-source").textContent = TESTS.source || "";
    const render = () => { const q = f.value.toLowerCase();
      list.innerHTML = TESTS.cases.filter(t => !q || (t.file + t.name).toLowerCase().includes(q)).map(t =>
        `<div class="t"><span class="s ${t.status}">${t.status === "pass" ? "✓" : "✗"}</span><span class="n">${t.file.replace("tests/", "")}::${t.name}</span><span class="d">${t.time}s</span></div>`).join(""); };
    f.oninput = render; render();
  })();

  /* --- live code */
  (() => {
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
    $("#code-reset").onclick = () => { ed.value = DEFAULT; };
    $("#code-break").onclick = () => { ed.value = ed.value.replace("u[0] += (-slack / aa) * a[0];", "u[0] -= (-slack / aa) * a[0];"); };
    function runTests() {
      const out = [];
      let project;
      try { project = new Function(`${ed.value}; return project;`)(); } catch (e) { $("#code-results").innerHTML = `<div class="t"><span class="s fail">✗</span><span class="n">code does not parse: ${e.message}</span><span></span></div>`; return; }
      const T = (name, f) => { try { const ok = f(); out.push([name, ok === true, ok === true ? "" : String(ok)]); } catch (e) { out.push([name, false, e.message]); } };
      T("safe action is unchanged", () => { const u = project([0.3, -0.2], [[[1, 0], -1], [[0, 1], -1]]); return Math.abs(u[0] - 0.3) + Math.abs(u[1] + 0.2) < 1e-9 || `got ${u}`; });
      T("output satisfies a feasible constraint", () => { const u = project([-0.5, 0], [[[1, 0], 0.2]]); return u[0] >= 0.2 - 1e-9 || `a.u = ${u[0].toFixed(3)} < 0.2`; });
      T("stays inside the actuator box", () => { const u = project([0.9, 0.9], [[[1, 1], 3]]); return (Math.abs(u[0]) <= 1 && Math.abs(u[1]) <= 1) || `got ${u}`; });
      T("head-on approach never collides (CT-MPE, 60 steps)", () => {
        const env = new SIM.Env("target", { seed: 1 }); env.pos[0] = [0.5, 0.2]; env.pos[1] = [-0.9, -0.9];
        for (let k = 0; k < 60; k++) { const cons = SIM_SHIELD_CONS(env, 0); const a = [project([0, 1], cons), [0, 0]]; const r = env.step(a, 0.05); if (r.collided[0]) return `collided at step ${k}`; }
        return true; });
      $("#code-results").innerHTML = out.map(([n, ok, msg]) => `<div class="t"><span class="s ${ok ? "pass" : "fail"}">${ok ? "✓" : "✗"}</span><span class="n">${n}${msg ? ` — ${msg}` : ""}</span><span></span></div>`).join("");
    }
    $("#code-run").onclick = runTests; onShow("Live code", runTests);
  })();
  function SIM_SHIELD_CONS(env, i) {   // constraint builder shared with the shield
    const res = []; const p = env.pos[i], v = env.vel[i], s = env.sens, d = env.damp;
    env.obstacles.forEach((o, k) => { const dp = [p[0] - o[0], p[1] - o[1]], R = env.radii[i] + env.obsR[k] + 0.02;
      const h = dp[0] ** 2 + dp[1] ** 2 - R * R, hd = 2 * (dp[0] * v[0] + dp[1] * v[1]);
      res.push([[2 * s * dp[0], 2 * s * dp[1]], -(2 * (v[0] ** 2 + v[1] ** 2) + 2 * (dp[0] * -d * v[0] + dp[1] * -d * v[1]) + 8 * hd + 16 * h)]); });
    return res;
  }

  /* --- reproduction */
  let repChart = null;
  (() => {
    const scs = [...new Set(Object.keys(G).filter(k => /^(epi|noepi|mappolag)\|/.test(k)).map(k => k.split("|")[1]))];
    const sel = $("#rep-scen"), met = $("#rep-metric");
    sel.innerHTML = (scs.length ? scs : ["formation", "target", "corridor"]).map(s => `<option>${s}</option>`).join("");
    function draw() {
      const sc = sel.value, meths = ["epi", "noepi", "mappolag"].filter(m => grp(m, sc));
      if (!meths.length) { $("#rep-table").innerHTML = pendingHTML("The main reproduction runs"); if (repChart) { repChart.destroy(); repChart = null; } return; }
      const ds = meths.map(m => { const g = grp(m, sc); return { label: METHOD[m][0], data: g.curve.episode.map((e, k) => ({ x: e, y: g.curve[met.value][k] })),
        borderColor: css(METHOD[m][1]), pointRadius: 0, borderWidth: 2, tension: 0.2 }; });
      const yl = { mean_dist: "mean distance to goal", violated: "fraction of episodes with a collision", reward: "cumulative reward" }[met.value];
      if (repChart) repChart.destroy();
      repChart = new Chart($("#rep-curve"), { type: "line", data: { datasets: ds }, options: { ...chartOpts({ x: "training episode", y: yl }), parsing: false,
        scales: { ...chartOpts({ x: "training episode", y: yl }).scales, x: { type: "linear", ...chartOpts({ x: "training episode" }).scales.x } } } });
      $("#rep-table").innerHTML = `<table><tr><th>Method</th><th class="num">violation rate</th><th class="num">distance</th><th class="num">reward</th></tr>${meths.map(m => { const g = grp(m, sc);
        return `<tr><td><span style="color:${css(METHOD[m][1])}">●</span> ${METHOD[m][0]}</td><td class="num">${fmt(g.violation_rate.mean)} ± ${fmt(g.violation_rate.std)}</td><td class="num">${fmt(g.mean_dist.mean, 3)} ± ${fmt(g.mean_dist.std, 3)}</td><td class="num">${fmt(g.reward.mean, 1)}</td></tr>`; }).join("")}</table>
        <p class="xs muted">Final evaluation, 100 held-out episodes per seed, mean ± std over ${grp(meths[0], sc).seeds.length} seeds.</p>`;
    }
    sel.onchange = draw; met.onchange = draw; onShow("Reproduction results", draw);
  })();

  /* --- EPI+ results */
  let plusChart = null;
  (() => {
    const view = $("#plus-view"), met = $("#plus-metric");
    const scs = ["formation", "target", "corridor"];
    function series(base, plus, settings, labels) {
      const val = (m, sc, st) => grp(m, sc)?.stress?.[st]?.[met.value]?.mean;
      const out = [];
      for (const sc of scs) { if (!grp(base, sc)?.stress && !grp(plus, sc)?.stress) continue;
        out.push({ sc, base: settings.map(s => val(base, sc, s)), plus: settings.map(s => val(plus, sc, s)), labels }); }
      return out;
    }
    function draw() {
      const v = view.value; let labels, ds = [], note = "";
      const ylab = met.value === "violation_rate" ? "violation rate" : "mean distance to goal";
      if (v === "ablation") {
        const ks = ["up_epi", "up_u1", "up_u2", "up_u4", "up_plus"], names = ["EPI", "+U1", "+U2", "+U4", "EPI+ (all)"];
        const settings = ["standard", "spawn", "dt_0.2", "noise_0.6"], sl = ["standard", "spawn", "Δt = 0.2", "noise 0.6"];
        if (!ks.some(k => grp(k, "formation")?.stress)) { $("#plus-notes").innerHTML = pendingHTML("The ablation runs"); if (plusChart) { plusChart.destroy(); plusChart = null; } return; }
        labels = sl; const cols = ["--epi", "--m2", "--m3", "--m4", "--plus"];
        ds = ks.map((k, j) => ({ label: names[j], data: settings.map(s => grp(k, "formation")?.stress?.[s]?.[met.value]?.mean ?? null), backgroundColor: css(cols[j]), borderRadius: 3 }));
        note = "Each upgrade trained alone on Formation for 10k episodes, then evaluated under each stress test.";
      } else {
        const map = { spawn: [["standard", "spawn", "spawn_shield"], ["standard", "obstacle spawned", "spawned + shield"]],
          dt: [["dt_0.03", "dt_0.05", "dt_0.1", "dt_0.15", "dt_0.2"], ["Δt 0.03", "0.05", "0.1", "0.15", "0.2"]],
          noise: [["standard", "noise_0.3", "noise_0.6", "noise_1.0"], ["no noise", "σ 0.3", "σ 0.6", "σ 1.0"]],
          shield: [["standard", "shield"], ["shield off", "shield on"]] }[v];
        const s = series("epistress", "epiplus", map[0], map[1]);
        if (!s.length) { $("#plus-notes").innerHTML = pendingHTML("The EPI and EPI+ stress tests"); if (plusChart) { plusChart.destroy(); plusChart = null; } return; }
        labels = s.flatMap(r => r.labels.map(l => `${r.sc} · ${l}`));
        ds = [{ label: "EPI", data: s.flatMap(r => r.base), backgroundColor: css("--epi"), borderRadius: 3 },
              { label: "EPI+", data: s.flatMap(r => r.plus), backgroundColor: css("--plus"), borderRadius: 3 }];
        note = { spawn: "An obstacle appears on an agent's path between steps 10 and 25. The base policy's observation has no slot for it.",
          dt: "The policy is run with a fixed decision interval for the same 5 s of physical time (paper Fig. 12 setting). Start positions are fixed and the policy is deterministic, so each bar is one repeated episode per seed: read it as 0, 1/3, 2/3 or 3/3 seeds violating.",
          noise: "Process noise added to the dynamics at test time (paper App. D.2 setting). U1 targets this.",
          shield: "The same trained policies, with and without the execution-time CBF shield." }[v];
      }
      if (plusChart) plusChart.destroy();
      plusChart = new Chart($("#plus-chart"), { type: "bar", data: { labels, datasets: ds }, options: chartOpts({ y: ylab, yMin: 0 }) });
      $("#plus-notes").innerHTML = `<h3>Reading this chart</h3><p class="small">${note}</p><p class="small muted">Lower is better. Bars are means over 3 seeds × 100 held-out episodes.</p>`;
    }
    view.onchange = draw; met.onchange = draw; onShow("EPI+ results", draw);
  })();

  /* --- final table */
  (() => {
    const rows = ["formation", "target", "corridor"].map(sc => [sc, grp("epistress", sc) || grp("epi", sc), grp("epiplus", sc)]).filter(r => r[1] || r[2]);
    if (!rows.length) { $("#final-table").innerHTML = pendingHTML("The headline EPI vs EPI+ numbers"); return; }
    const cell = (g, k, st, d = 2) => { const v = st ? g?.stress?.[st]?.[k]?.mean : g?.[k]?.mean; return fmt(v, d); };
    $("#final-table").innerHTML = `<h3>Headline numbers (mean over seeds, 100 held-out episodes)</h3><div class="table-wrap"><table>
      <tr><th>Scenario</th><th class="num">EPI viol.</th><th class="num">EPI + shield viol.</th><th class="num">EPI+ viol.</th><th class="num">EPI viol. with spawn</th><th class="num">EPI+ viol. with spawn</th><th class="num">EPI dist.</th><th class="num">EPI+ dist.</th></tr>
      ${rows.map(([sc, a, b]) => `<tr><td>${sc}</td><td class="num">${cell(a, "violation_rate")}</td><td class="num">${cell(a, "violation_rate", "shield")}</td><td class="num">${cell(b, "violation_rate", "shield")}</td><td class="num">${cell(a, "violation_rate", "spawn")}</td><td class="num">${cell(b, "violation_rate", "spawn_shield")}</td><td class="num">${cell(a, "mean_dist", null, 3)}</td><td class="num">${cell(b, "mean_dist", "shield", 3)}</td></tr>`).join("")}
    </table></div><p class="xs muted">EPI+ numbers are with the shield on, as deployed. The "EPI + shield" column applies only U3 to the base policy, which separates the shield's effect from the learning-side upgrades.</p>`;
  })();

  /* ---------------------------------------------------------- sandbox */
  (() => {
    const L = $("#sb-left"), R = $("#sb-right");
    const scs = Object.keys(POLICIES).filter(k => k.startsWith("epi_")).map(k => k.slice(4)).filter(sc => POLICIES[`epiplus_${sc}`]);
    const sel = $("#sb-scen"); sel.innerHTML = (scs.length ? scs : ["formation"]).map(s => `<option>${s}</option>`).join("");
    const parts = [];
    Object.entries(parity).forEach(([k, e]) => parts.push(`${k}: max |JS − PyTorch| = ${isFinite(e) ? e.toExponential(1) : "n/a"}`));
    $("#sb-parity").textContent = parts.length ? `Policy check on load (exported test vectors): ${parts.join(" · ")}` : "Trained policy weights are not embedded in this build yet, so both sides run a simple goal-seeking controller.";
    let st, playing = true, seed = 5, lastAuto = -1;
    function mk() {
      const sc = sel.value, pe = polKey("epi", sc), pp = polKey("epiplus", sc);
      const noise = +$("#sb-noise").value;
      st = { sc, pe, pp, t: 0, steps: 0,
        L: { env: new SIM.Env(sc, { obsMode: pe ? pe.obs_mode : "official", noise, seed }), trails: [], hits: 0, hitNow: [], dist: 0, n: 0, shield: [] },
        R: { env: new SIM.Env(sc, { obsMode: pp ? pp.obs_mode : "knn", noise, seed }), trails: [], hits: 0, hitNow: [], dist: 0, n: 0, shield: [], interventions: 0 } };
      for (const s of [st.L, st.R]) s.trails = s.env.pos.map(p => [p.slice()]);
      lastAuto = -1;
    }
    function stepSide(s, pol, useShield) {
      const dt = +$("#sb-dt").value, obs = s.env.observations();
      let a = pol ? SIM.policyAct(pol, obs, dt) : goalSeek(s.env);
      s.shield = s.env.pos.map(() => false);
      if (useShield) { const before = a.map(x => x.slice()); const r = SIM.shield(s.env, a); a = r.actions; s.interventions = (s.interventions || 0) + r.active;
        s.shield = a.map((x, i) => Math.abs(x[0] - before[i][0]) + Math.abs(x[1] - before[i][1]) > 1e-9); }
      const r = s.env.step(a, dt);
      s.hitNow = r.collided; s.hits += r.collided.filter(Boolean).length; s.dist += r.dist.reduce((x, y) => x + y, 0) / r.dist.length; s.n++;
      s.env.pos.forEach((p, i) => { s.trails[i].push(p.slice()); if (s.trails[i].length > 80) s.trails[i].shift(); });
    }
    const statHTML = (s, extra) => `<div class="stat ${s.hits ? "alert" : "ok"}"><b>${s.hits}</b><span>collision steps</span></div>
      <div class="stat"><b>${fmt(s.n ? s.dist / s.n : 0, 3)}</b><span>mean distance</span></div>
      <div class="stat"><b>${fmt(s.env.t, 1)}s</b><span>time</span></div>${extra}`;
    function render() {
      drawScene(L, st.L.env, { color: css("--epi"), trails: st.L.trails, hit: st.L.hitNow });
      drawScene(R, st.R.env, { color: css("--plus"), trails: st.R.trails, hit: st.R.hitNow, shielded: st.R.shield });
      $("#sb-left-stats").innerHTML = statHTML(st.L, `<div class="stat"><b>${st.L.env.obstacles.length - st.L.env.sc.obs.length}</b><span>dropped obstacles</span></div>`);
      $("#sb-right-stats").innerHTML = statHTML(st.R, `<div class="stat"><b>${st.R.interventions || 0}</b><span>shield corrections</span></div>`);
      $("#sb-left-hud").textContent = st.pe ? `trained EPI · ${st.pe.run}` : "goal-seeking stand-in (no weights embedded)";
      $("#sb-right-hud").textContent = st.pp ? `trained EPI+ · ${st.pp.run}` : "goal-seeking stand-in + shield";
    }
    function tick() {
      if (playing && slides[cur] === L.closest(".slide")) {
        if ($("#sb-auto").checked && st.steps === 15 && lastAuto !== st.steps) { lastAuto = st.steps;
          const r = SIM.rng(seed + st.steps); const i = Math.floor(r.u() * st.L.env.n), p = st.L.env.pos[i], g = st.L.env.goals()[i];
          const c = [p[0] + 0.5 * (g[0] - p[0]), p[1] + 0.5 * (g[1] - p[1])]; drop(c); }
        stepSide(st.L, st.pe, false); stepSide(st.R, st.pp, $("#sb-shield").checked); st.steps++;
        if (st.L.env.t > 6) { seed++; mk(); }
        render();
      }
      setTimeout(() => requestAnimationFrame(tick), 60);
    }
    function drop(c) {
      const near = st.L.env.pos.some((p, i) => Math.hypot(p[0] - c[0], p[1] - c[1]) < 0.07 + st.L.env.radii[i] + 0.02);
      if (near) return;
      st.L.env.addObstacle(c, 0.07); st.R.env.addObstacle(c, 0.07); render();
    }
    for (const c of [L, R]) {
      c.addEventListener("click", e => drop(toWorld(c, e)));
      c.addEventListener("keydown", e => { if (e.key === "Enter") { const g = st.L.env.goals()[0], p = st.L.env.pos[0]; drop([(p[0] + g[0]) / 2, (p[1] + g[1]) / 2]); } });
    }
    $("#sb-play").onclick = () => { playing = !playing; $("#sb-play").textContent = playing ? "Pause" : "Play"; };
    $("#sb-reset").onclick = () => { mk(); render(); };
    sel.onchange = () => { mk(); render(); };
    $("#sb-noise").oninput = () => { $("#sb-noise-out").textContent = (+$("#sb-noise").value).toFixed(2); mk(); render(); };
    $("#sb-dt").oninput = () => { $("#sb-dt-out").textContent = (+$("#sb-dt").value).toFixed(2); };
    $("#sb-dt-out").textContent = "0.10"; $("#sb-noise-out").textContent = "0.00";
    mk(); onShow("Live sandbox", render); tick();
  })();

  /* ---------------------------------------------------------- startup */
  function redrawAll() {
    epi.draw(); surf.draw();
    [dtChart, oscChart, repChart, plusChart].forEach(ch => { if (ch) { const o = ch.options; ch.destroy(); } });
    dtChart = oscChart = repChart = plusChart = null;
    show(cur, false);
  }
  window.addEventListener("resize", () => { clearTimeout(window.__rz); window.__rz = setTimeout(() => show(cur, false), 150); });
  const m = /^#slide-(\d+)$/.exec(location.hash || "");
  show(m ? +m[1] - 1 : 0, false);
  window.addEventListener("hashchange", () => { const k = /^#slide-(\d+)$/.exec(location.hash); if (k) show(+k[1] - 1, false); });
})();
