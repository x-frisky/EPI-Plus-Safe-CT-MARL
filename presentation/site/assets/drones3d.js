/* Live 3D view of the continuous-time multi-agent task: each agent is a quadcopter drone,
   obstacles are towers, goals are landing pads. The physics and the trained policies are the
   same 2-D simulator (sim.js); drones fly it at a fixed altitude, tilt with their acceleration,
   and are smoothed between decisions. Drag to orbit, scroll to zoom, click the ground to
   drop a new obstacle. Needs three.js r128. */
"use strict";
const Drones3D = (() => {
  const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
  const col = n => new THREE.Color(css(n) || "#888");
  const ALT = 0.2;                                   // flying altitude (world units; arena is 2 x 2)
  const W = (p) => new THREE.Vector3(p[0], 0, -p[1]); // sim (x, y) -> world (x, 0, -y)

  function makeDrone(color, r) {
    const g = new THREE.Group();
    const s = 1.6 * Math.max(r, 0.03) / 0.05;     // drawn larger than the collision radius so it reads on screen              // scale to the agent's collision radius
    const dark = new THREE.MeshStandardMaterial({ color: 0x2b2f45, roughness: 0.5, metalness: 0.4 });
    const shell = new THREE.MeshStandardMaterial({ color, roughness: 0.35, metalness: 0.2 });
    const body = new THREE.Mesh(new THREE.BoxGeometry(0.05, 0.018, 0.05), shell); body.castShadow = true; g.add(body);
    const dome = new THREE.Mesh(new THREE.SphereGeometry(0.018, 16, 10, 0, Math.PI * 2, 0, Math.PI / 2), dark); dome.position.y = 0.009; g.add(dome);
    const rotors = [];
    for (let k = 0; k < 4; k++) {
      const a = Math.PI / 4 + k * Math.PI / 2, ex = Math.cos(a) * 0.045, ez = Math.sin(a) * 0.045;
      const arm = new THREE.Mesh(new THREE.BoxGeometry(0.064, 0.007, 0.009), shell); arm.position.set(ex / 2, 0, ez / 2); arm.rotation.y = -a; arm.castShadow = true; g.add(arm);
      const motor = new THREE.Mesh(new THREE.CylinderGeometry(0.008, 0.008, 0.012, 12), dark); motor.position.set(ex, 0.004, ez); g.add(motor);
      const rot = new THREE.Group(); rot.position.set(ex, 0.012, ez);
      for (let b = 0; b < 2; b++) { const blade = new THREE.Mesh(new THREE.BoxGeometry(0.046, 0.0015, 0.006), new THREE.MeshStandardMaterial({ color: 0xdfe3f0, roughness: 0.6 }));
        blade.rotation.y = b * Math.PI / 2; rot.add(blade); }
      const disc = new THREE.Mesh(new THREE.CircleGeometry(0.024, 24), new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.32, side: THREE.DoubleSide }));
      disc.rotation.x = -Math.PI / 2; rot.add(disc); g.add(rot); rotors.push(rot);
    }
    const led = new THREE.Mesh(new THREE.SphereGeometry(0.008, 10, 10), new THREE.MeshBasicMaterial({ color: 0xffffff })); led.position.set(0, -0.006, 0.026); g.add(led);
    const hit = new THREE.Mesh(new THREE.SphereGeometry(0.07, 20, 14), new THREE.MeshBasicMaterial({ color: col("--bad"), transparent: true, opacity: 0, depthWrite: false }));
    g.add(hit);
    const bubble = new THREE.Mesh(new THREE.SphereGeometry(0.075, 24, 16), new THREE.MeshBasicMaterial({ color: col("--safe"), transparent: true, opacity: 0, depthWrite: false, wireframe: true }));
    g.add(bubble);
    g.scale.setScalar(s);
    return { g, rotors, hit, bubble, tilt: new THREE.Vector2(), shown: null, lastVel: [0, 0] };
  }

  function View(canvas, opts = {}) {
    const box = canvas.parentElement;
    const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
    renderer.shadowMap.enabled = true; renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    const scene = new THREE.Scene();
    const cam = new THREE.PerspectiveCamera(38, 1, 0.05, 40);
    let theta = opts.theta ?? -Math.PI / 2, phi = opts.phi ?? 0.95, radius = opts.radius ?? 3.0, auto = !!opts.autoOrbit;
    const sky = () => { const dark = getComputedStyle(document.documentElement).colorScheme === "dark" || document.documentElement.dataset.theme === "dark";
      return dark ? 0x141733 : 0xe8ecf7; };
    scene.background = new THREE.Color(sky()); scene.fog = new THREE.Fog(sky(), 4, 11);
    scene.add(new THREE.HemisphereLight(0xffffff, 0x8a90ae, 0.75));
    const sun = new THREE.DirectionalLight(0xffffff, 0.85); sun.position.set(1.6, 3.2, 1.2); sun.castShadow = true;
    sun.shadow.mapSize.set(1024, 1024); Object.assign(sun.shadow.camera, { left: -1.6, right: 1.6, top: 1.6, bottom: -1.6, near: 0.5, far: 8 });
    scene.add(sun);
    // ground, arena pad, grid, low walls, and a few buildings outside the arena for scale
    const ground = new THREE.Mesh(new THREE.PlaneGeometry(30, 30), new THREE.MeshStandardMaterial({ color: 0xcfd5e4, roughness: 1 }));
    ground.rotation.x = -Math.PI / 2; ground.position.y = -0.002; ground.receiveShadow = true; scene.add(ground);
    const pad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), new THREE.MeshStandardMaterial({ color: 0xf4f6fb, roughness: 0.9 }));
    pad.rotation.x = -Math.PI / 2; pad.receiveShadow = true; scene.add(pad);
    const grid = new THREE.GridHelper(2, 8, 0xb9bfd3, 0xd9ddea); grid.position.y = 0.001; scene.add(grid);
    const wallM = new THREE.MeshStandardMaterial({ color: 0x9aa1bb, roughness: 0.8 });
    [[0, 1.01, 2.04, 0.02], [0, -1.01, 2.04, 0.02], [1.01, 0, 0.02, 2.04], [-1.01, 0, 0.02, 2.04]].forEach(([x, y, w, d]) => {
      const m = new THREE.Mesh(new THREE.BoxGeometry(w, 0.04, d), wallM); m.position.set(x, 0.02, -y); m.castShadow = m.receiveShadow = true; scene.add(m); });
    const bM = new THREE.MeshStandardMaterial({ color: 0xbfc5d8, roughness: 0.9 });
    [[-2.2, 1.6, 0.5, 0.9], [2.4, 1.2, 0.6, 1.4], [-2.6, -1.4, 0.7, 0.6], [2.1, -2.0, 0.5, 1.1], [0.2, 2.8, 0.9, 0.7], [-0.9, -2.9, 0.6, 1.2]].forEach(([x, y, w, h]) => {
      const m = new THREE.Mesh(new THREE.BoxGeometry(w, h, w), bM); m.position.set(x, h / 2, -y); m.castShadow = m.receiveShadow = true; scene.add(m); });

    const dyn = new THREE.Group(); scene.add(dyn);
    let drones = [], towers = [], pads = [], trails = [], key = "", color = opts.color || "--plus";

    function build(env) {
      dyn.clear(); drones = []; towers = []; pads = []; trails = [];
      const c = col(color);
      env.pos.forEach((p, i) => { const d = makeDrone(c, env.radii[i]); dyn.add(d.g); drones.push(d);
        const geo = new THREE.BufferGeometry(); geo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(240 * 3), 3)); geo.setDrawRange(0, 0);
        const line = new THREE.Line(geo, new THREE.LineBasicMaterial({ color: c, transparent: true, opacity: 0.55 })); dyn.add(line); trails.push(line); });
      const goals = env.sc.nearest ? env.sc.goals : env.goals();
      goals.forEach(gp => { const gr = new THREE.Group(); gr.position.copy(W(gp));
        const base = new THREE.Mesh(new THREE.CylinderGeometry(0.055, 0.06, 0.008, 32), new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.6 })); base.position.y = 0.004; base.receiveShadow = true; gr.add(base);
        const ring = new THREE.Mesh(new THREE.TorusGeometry(0.045, 0.005, 8, 40), new THREE.MeshBasicMaterial({ color: col("--safe") })); ring.rotation.x = Math.PI / 2; ring.position.y = 0.01; gr.add(ring);
        const beam = new THREE.Mesh(new THREE.CylinderGeometry(0.004, 0.004, 0.4, 8), new THREE.MeshBasicMaterial({ color: col("--safe"), transparent: true, opacity: 0.25 })); beam.position.y = 0.2; gr.add(beam);
        dyn.add(gr); pads.push(ring); });
      syncObstacles(env); key = `${env.name}|${env.n}`;
    }
    function syncObstacles(env) {
      while (towers.length < env.obstacles.length) {
        const k = towers.length, o = env.obstacles[k], r = env.obsR[k], sp = env.spawned[k];
        const h = sp ? 0.55 : 0.38 + 0.08 * ((k * 37) % 5) / 4;
        const mat = new THREE.MeshStandardMaterial({ color: sp ? col("--bad") : 0x8b92ad, roughness: 0.7, metalness: 0.05, emissive: sp ? col("--bad") : 0x000000, emissiveIntensity: sp ? 0.25 : 0 });
        const t = new THREE.Mesh(new THREE.CylinderGeometry(r, r, h, 40), mat); t.position.copy(W(o)); t.position.y = sp ? 1.2 : h / 2;
        t.castShadow = t.receiveShadow = true; t.userData = { h, drop: sp }; dyn.add(t); towers.push(t);
        const cap = new THREE.Mesh(new THREE.TorusGeometry(r, 0.006, 8, 40), new THREE.MeshBasicMaterial({ color: sp ? col("--bad") : 0x5b6280 }));
        cap.rotation.x = Math.PI / 2; cap.position.y = h / 2; t.add(cap);
      }
    }
    const tmp = new THREE.Vector3();
    function sync(env, o = {}) {
      if (key !== `${env.name}|${env.n}` || towers.length > env.obstacles.length || o.rebuild) build(env);
      syncObstacles(env);
      env.pos.forEach((p, i) => { const d = drones[i]; const target = W(p); target.y = ALT;
        if (!d.shown || o.snap) d.shown = target.clone();
        const v = env.vel[i], acc = [(v[0] - d.lastVel[0]), (v[1] - d.lastVel[1])]; d.lastVel = v.slice();
        d.tilt.lerp(new THREE.Vector2(THREE.MathUtils.clamp(acc[0] * 4 + v[0] * 0.35, -0.5, 0.5), THREE.MathUtils.clamp(acc[1] * 4 + v[1] * 0.35, -0.5, 0.5)), 0.5);
        d.target = target; d.hitNow = o.hit && o.hit[i]; d.shield = o.shielded && o.shielded[i];
        if (o.trails && o.trails[i]) { const tr = o.trails[i], arr = trails[i].geometry.attributes.position.array, n = Math.min(tr.length, 240);
          for (let k = 0; k < n; k++) { const q = tr[tr.length - n + k]; arr[3 * k] = q[0]; arr[3 * k + 1] = ALT - 0.01; arr[3 * k + 2] = -q[1]; }
          trails[i].geometry.attributes.position.needsUpdate = true; trails[i].geometry.setDrawRange(0, n); } });
    }
    let last = performance.now(), spin = 0;
    function render() {
      const now = performance.now(), dts = Math.min(0.05, (now - last) / 1000); last = now; spin += dts;
      const w = box.clientWidth, h = box.clientHeight, k = (window.DECK ? DECK.scale() : 1) * Math.min(devicePixelRatio || 1, 2);
      renderer.setPixelRatio(k); renderer.setSize(w, h, false); cam.aspect = w / Math.max(1, h); cam.updateProjectionMatrix();
      if (auto) theta += dts * 0.08;
      cam.position.set(radius * Math.sin(phi) * Math.cos(theta), radius * Math.cos(phi), radius * Math.sin(phi) * Math.sin(theta)); cam.lookAt(0, 0.05, 0);
      drones.forEach((d, i) => { if (!d.target) return;
        d.shown.lerp(d.target, 1 - Math.exp(-dts * 14));
        d.g.position.copy(d.shown); d.g.position.y += 0.008 * Math.sin(spin * 3 + i * 1.7);
        d.g.rotation.set(-d.tilt.y, 0, -d.tilt.x);
        d.rotors.forEach((r, j) => { r.rotation.y += dts * (55 + 6 * j) * (j % 2 ? 1 : -1); });
        d.hit.material.opacity = THREE.MathUtils.lerp(d.hit.material.opacity, d.hitNow ? 0.45 : 0, 0.3);
        d.bubble.material.opacity = THREE.MathUtils.lerp(d.bubble.material.opacity, d.shield ? 0.55 : 0, 0.25); });
      towers.forEach(t => { if (t.position.y > t.userData.h / 2 + 1e-3) t.position.y = Math.max(t.userData.h / 2, t.position.y - dts * 4); });
      pads.forEach((p, i) => { p.scale.setScalar(1 + 0.08 * Math.sin(spin * 2.5 + i)); });
      renderer.render(scene, cam);
    }
    // orbit, zoom, click-to-drop
    let drag = null, moved = 0;
    canvas.addEventListener("pointerdown", e => { drag = [e.clientX, e.clientY]; moved = 0; auto = false; canvas.setPointerCapture(e.pointerId); });
    canvas.addEventListener("pointermove", e => { if (!drag) return; const dx = e.clientX - drag[0], dy = e.clientY - drag[1]; moved += Math.abs(dx) + Math.abs(dy);
      theta += dx * 0.008; phi = THREE.MathUtils.clamp(phi - dy * 0.006, 0.25, 1.35); drag = [e.clientX, e.clientY]; });
    canvas.addEventListener("pointerup", e => { const wasClick = drag && moved < 6; drag = null;
      if (!wasClick || !opts.onDrop) return;
      const r = canvas.getBoundingClientRect(), ndc = new THREE.Vector2(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
      const ray = new THREE.Raycaster(); ray.setFromCamera(ndc, cam);
      const hitP = ray.ray.intersectPlane(new THREE.Plane(new THREE.Vector3(0, 1, 0), 0), tmp);
      if (hitP && Math.abs(hitP.x) < 0.95 && Math.abs(hitP.z) < 0.95) opts.onDrop([hitP.x, -hitP.z]); });
    canvas.addEventListener("wheel", e => { e.preventDefault(); radius = THREE.MathUtils.clamp(radius + e.deltaY * 0.002, 1.6, 6); }, { passive: false });
    return { sync, render, setColor(c) { color = c; key = ""; }, retheme() { scene.background = new THREE.Color(sky()); scene.fog.color = new THREE.Color(sky()); key = ""; } };
  }
  return { View, available: () => typeof THREE !== "undefined" };
})();
