/* Deck engine: scales the 1920x1080 stage, slide navigation within a page and across
   pages, navbar, progress bar, footer, presenter notes (N), theme (T), per-page timer.
   TEAM holds the presenter name shown on every page. */
"use strict";
const TEAM = ["Syed Mohsin Ali", "Syed Mohsin Ali", "Syed Mohsin Ali", "Syed Mohsin Ali", "Syed Mohsin Ali"];
const PAGES = [
  { id: "home", file: "index.html", label: "Home", topic: "Overview" },
  { id: "m1", file: "m1.html", label: "Problem", topic: "Problem & theory" },
  { id: "m2", file: "m2.html", label: "Algorithm", topic: "Algorithm & audit" },
  { id: "m3", file: "m3.html", label: "Environment", topic: "Environments" },
  { id: "m4", file: "m4.html", label: "Tests", topic: "Tests & reproduction" },
  { id: "m5", file: "m5.html", label: "EPI+", topic: "EPI+ & live demo" },
  { id: "tour", file: "tour.html", label: "Auto demo", topic: "Automated demo" },
  { id: "live", file: "live.html", label: "Live", topic: "Live Python demo" },
];
const DECK = (() => {
  const $ = (s, r = document) => r.querySelector(s), $$ = (s, r = document) => [...r.querySelectorAll(s)];
  const store = { get(k) { try { return localStorage.getItem(k); } catch (e) { return null; } },
                  set(k, v) { try { localStorage.setItem(k, v); } catch (e) { /* storage blocked */ } } };
  const stage = $("#stage"), page = stage.dataset.page, pi = PAGES.findIndex(p => p.id === page);
  const slides = $$("#stage > section"), hooks = {};
  let cur = 0, scale = 1;
  const member = pi > 0 && pi <= TEAM.length ? pi : 0;

  // chrome
  const nav = document.createElement("div"); nav.className = "navbar";
  nav.innerHTML = `<div class="logo">E+</div><a class="brand" href="index.html">EPI+ · Safe MARL</a>
    <nav class="links" aria-label="Presentation sections">${PAGES.map(p => `<a href="${p.file}" class="${p.id === page ? "on" : ""}">${p.label}</a>`).join("")}</nav>
    <div class="right"><button class="iconbtn" id="notes-btn" aria-pressed="false" title="Presenter notes (N)">Notes</button>
    <button class="iconbtn" id="theme-btn" title="Light / dark (T)" aria-label="Toggle light or dark theme">◐</button></div>`;
  const prog = document.createElement("div"); prog.className = "prog"; prog.innerHTML = `<div class="progfill"></div>`;
  const foot = document.createElement("div"); foot.className = "foot";
  foot.innerHTML = `<div class="who">${member ? `<span class="pill"><span class="dot v"></span>${TEAM[member - 1]} · ${PAGES[pi].topic}</span>` : `<span>EPI+ · Reinforcement Learning course project</span>`}</div>
    <div class="who"><span class="timer" id="timer"></span><span id="pg"></span></div>`;
  stage.append(prog, nav, foot);
  $$("[data-member]").forEach(e => { e.textContent = TEAM[+e.dataset.member - 1]; });
  const notes = document.createElement("div"); notes.id = "notes"; notes.hidden = true; notes.innerHTML = "<h4></h4><p></p>";
  document.body.append(notes);

  function fit() {
    const W = innerWidth, H = innerHeight; scale = Math.min(W / 1920, H / 1080);
    stage.style.transform = `translate(${(W - 1920 * scale) / 2}px, ${(H - 1080 * scale) / 2}px) scale(${scale})`;
  }
  function show(i) {
    cur = Math.max(0, Math.min(slides.length - 1, i));
    slides.forEach((s, k) => s.classList.toggle("cur", k === cur));
    $(".progfill").style.width = `${(cur + 1) / slides.length * 100}%`;
    $("#pg").textContent = `${cur + 1} / ${slides.length}`;
    const s = slides[cur];
    $("h4", notes).textContent = `Presenter notes · ${PAGES[pi].label} ${cur + 1}/${slides.length}`;
    $("p", notes).textContent = $(".notes", s)?.textContent.trim() || "No notes for this slide.";
    try { history.replaceState(null, "", `#${cur + 1}`); } catch (e) { /* hash blocked */ }
    (hooks[s.id] || []).forEach(f => { try { f(); } catch (e) { console.error(e); } });
  }
  function go(d) {
    const n = cur + d;
    if (n >= slides.length && pi < PAGES.length - 1) { location.href = `${PAGES[pi + 1].file}#1`; return; }
    if (n < 0 && pi > 0) { location.href = `${PAGES[pi - 1].file}#last`; return; }
    show(n);
  }
  const toggleNotes = () => { notes.hidden = !notes.hidden; $("#notes-btn").setAttribute("aria-pressed", String(!notes.hidden)); store.set("notes", notes.hidden ? "0" : "1"); };
  const toggleTheme = () => { const r = document.documentElement, dark = matchMedia("(prefers-color-scheme: dark)").matches;
    const now = r.dataset.theme || (dark ? "dark" : "light"); r.dataset.theme = now === "dark" ? "light" : "dark"; store.set("theme", r.dataset.theme);
    show(cur); };
  if (store.get("theme")) document.documentElement.dataset.theme = store.get("theme");
  $("#notes-btn").onclick = toggleNotes; $("#theme-btn").onclick = toggleTheme;
  if (store.get("notes") === "1") toggleNotes();
  document.addEventListener("keydown", e => {
    if (e.target.matches("input, textarea, select, summary")) return;
    if (["ArrowRight", "PageDown", " "].includes(e.key)) { e.preventDefault(); go(1); }
    else if (["ArrowLeft", "PageUp"].includes(e.key)) { e.preventDefault(); go(-1); }
    else if (e.key === "n" || e.key === "N") toggleNotes();
    else if (e.key === "t" || e.key === "T") toggleTheme();
    else if (e.key === "Home") show(0); else if (e.key === "End") show(slides.length - 1);
    else if (/^[1-6]$/.test(e.key) && e.altKey) location.href = PAGES[+e.key - 1].file;
  });
  // presenter timer: time since this page was opened
  const t0 = Date.now();
  setInterval(() => { const s = Math.floor((Date.now() - t0) / 1000); $("#timer").textContent = `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`; }, 1000);
  addEventListener("resize", () => { fit(); clearTimeout(window.__rz); window.__rz = setTimeout(() => show(cur), 150); });
  fit();
  // print mode (?print, used by scripts/export_pdf.py): FAQ answers open, nothing hidden behind a click
  if (/[?&]print\b/.test(location.search)) { $$("details").forEach(d => { d.open = true; }); stage.classList.add("print"); }
  const start = () => { const h = (location.hash || "").slice(1);
    stage.classList.add("noanim");            // first slide appears at once, even while assets load
    show(h === "last" ? slides.length - 1 : (+h || 1) - 1);
    setTimeout(() => stage.classList.remove("noanim"), 800); };
  return {
    onShow(id, f) { (hooks[id] = hooks[id] || []).push(f); },
    isCur(el) { return !!el && slides[cur] === el.closest("section"); },
    scale: () => scale, start,
  };
})();
