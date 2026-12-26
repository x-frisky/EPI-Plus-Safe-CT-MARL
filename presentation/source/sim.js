/* JS port of src/epiplus/envs/ct_mpe.py, the PolicyNet forward pass, the U3 CBF shield
   (src/epiplus/safety/cbf_shield.py) and the coupled oscillator. Kept line-for-line close
   to the Python so the browser demo runs the same physics as training. */
"use strict";

const SIM = (() => {
  const ARENA = 1.0;
  const SCEN = {
    target: { starts: [[0.5, -0.5], [0, -0.5]], goals: [[0, 0.8], [0.8, 0.8]], obs: [[0.5, 0.5]], obsR: [0.05], r: 0.02 },
    formation: { starts: [[0, 0.6], [-0.6, -0.6], [0.6, -0.6]], goals: [[0.43, 0.35], [0, -0.39], [-0.43, 0.35]],
      obs: [[0, 0], [-0.6, 0]], obsR: [0.07, 0.07], r: 0.05 },
    line: { starts: [[0.5, -0.5], [-0.5, -0.5], [0, -0.5]], goals: [[0, 0.8], [0.8, 0.8], [-0.8, 0.8]],
      obs: [[-0.2, 0], [0.5, 0.5]], obsR: [0.05, 0.05], r: 0.02 },
    corridor: { starts: [[-0.38, -0.35], [0.3, -0.5], [0.03, -0.24]], goals: [[0.3, 0.7], [-0.3, 0.65], [0.09, 0.82]],
      obs: [[-0.4, 0.15], [0.4, 0.15]], obsR: [0.3, 0.3], r: 0.05 },
    coop_nav: { starts: [[-0.6, -0.6], [0, -0.6], [0.6, -0.6]], goals: [[-0.5, 0.5], [0, 0.7], [0.5, 0.5]],
      obs: [], obsR: [], r: 0.05, nearest: true, jitter: 0.2 },
  };

  function rng(seed) {                      // mulberry32 + Box-Muller
    let a = seed >>> 0;
    const u = () => { a |= 0; a = (a + 0x6D2B79F5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
    let spare = null;
    const normal = () => { if (spare !== null) { const s = spare; spare = null; return s; }
      let x, y, r; do { x = u() * 2 - 1; y = u() * 2 - 1; r = x * x + y * y; } while (r === 0 || r >= 1);
      const f = Math.sqrt(-2 * Math.log(r) / r); spare = y * f; return x * f; };
    return { u, normal, uniform: (lo, hi) => lo + (hi - lo) * u() };
  }

  const clip = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
  const norm = (x, y) => Math.hypot(x, y);

  class Env {
    constructor(name, opt = {}) {
      this.name = name; this.sc = SCEN[name];
      this.sens = 2.0; this.damp = 2.5;
      this.noise = opt.noise || 0; this.obsMode = opt.obsMode || "official";
      this.kObs = opt.kObs || 3; this.kAg = opt.kAgents || 2;
      this.rng = rng(opt.seed ?? 1);
      this.n = this.sc.starts.length;
      this.reset();
    }
    reset() {
      this.pos = this.sc.starts.map(p => p.slice());
      if (this.sc.jitter) for (const p of this.pos) { p[0] = clip(p[0] + this.rng.uniform(-this.sc.jitter, this.sc.jitter), -1, 1);
        p[1] = clip(p[1] + this.rng.uniform(-this.sc.jitter, this.sc.jitter), -1, 1); }
      this.vel = this.pos.map(() => [0, 0]);
      this.obstacles = this.sc.obs.map(o => o.slice());
      this.obsR = this.sc.obsR.slice();
      this.spawned = this.obstacles.map(() => false);
      this.radii = this.pos.map(() => this.sc.r);
      this.t = 0;
    }
    addObstacle(p, r) { this.obstacles.push(p.slice()); this.obsR.push(r); this.spawned.push(true); }
    goals() {
      if (!this.sc.nearest) return this.sc.goals.slice(0, this.n);
      return this.pos.map(p => { let best = null, bd = 1e9;
        for (const g of this.sc.goals) { const d = norm(p[0] - g[0], p[1] - g[1]); if (d < bd) { bd = d; best = g; } } return best; });
    }
    gaps() {   // agent-obstacle (N x M) and agent-agent (N x N) signed gaps
      const ao = this.pos.map((p, i) => this.obstacles.map((o, k) => norm(p[0] - o[0], p[1] - o[1]) - (this.radii[i] + this.obsR[k])));
      const aa = this.pos.map((p, i) => this.pos.map((q, j) => i === j ? Infinity : norm(p[0] - q[0], p[1] - q[1]) - (this.radii[i] + this.radii[j])));
      return { ao, aa };
    }
    step(actions, dt) {
      for (let i = 0; i < this.n; i++) {
        const u = [clip(actions[i][0], -1, 1), clip(actions[i][1], -1, 1)];
        for (let d = 0; d < 2; d++) {
          this.vel[i][d] += (this.sens * u[d] - this.damp * this.vel[i][d]) * dt;
          this.pos[i][d] += this.vel[i][d] * dt;
        }
        if (this.noise > 0) { const s = this.noise * Math.sqrt(dt);
          for (let d = 0; d < 2; d++) { this.pos[i][d] += s * this.rng.normal(); this.vel[i][d] += s * this.rng.normal(); } }
        this.pos[i][0] = clip(this.pos[i][0], -ARENA, ARENA); this.pos[i][1] = clip(this.pos[i][1], -ARENA, ARENA);
      }
      this.t += dt;
      const { ao, aa } = this.gaps();
      const collided = this.pos.map((_, i) => ao[i].some(g => g < 0) || aa[i].some(g => g < 0));
      const g = this.goals();
      const dist = this.pos.map((p, i) => norm(p[0] - g[i][0], p[1] - g[i][1]));
      return { collided, dist };
    }
    observations() {
      const g = this.goals(), out = [];
      for (let i = 0; i < this.n; i++) {
        const p = this.pos[i], v = this.vel[i];
        const o = [v[0], v[1], p[0], p[1], g[i][0] - p[0], g[i][1] - p[1]];
        if (this.obsMode === "official") {
          const m0 = this.sc.obs.length;   // the base policy only knows the original obstacles
          for (let k = 0; k < m0; k++) o.push(this.obstacles[k][0] - p[0], this.obstacles[k][1] - p[1]);
          for (let j = 0; j < this.n; j++) if (j !== i) o.push(this.pos[j][0] - p[0], this.pos[j][1] - p[1]);
        } else {
          const ob = this.obstacles.map((q, k) => ({ k, rel: [q[0] - p[0], q[1] - p[1]], gap: norm(q[0] - p[0], q[1] - p[1]) - this.obsR[k] }))
            .sort((a, b) => a.gap - b.gap).slice(0, this.kObs);
          for (let s = 0; s < this.kObs; s++) { const e = ob[s]; if (e) o.push(e.rel[0], e.rel[1], this.obsR[e.k], 1); else o.push(0, 0, 0, 0); }
          const ag = [];
          for (let j = 0; j < this.n; j++) if (j !== i) ag.push({ rel: [this.pos[j][0] - p[0], this.pos[j][1] - p[1]] });
          ag.forEach(e => e.d = norm(e.rel[0], e.rel[1])); ag.sort((a, b) => a.d - b.d);
          for (let s = 0; s < this.kAg; s++) { const e = ag[s]; if (e) o.push(e.rel[0], e.rel[1], 1); else o.push(0, 0, 0); }
        }
        out.push(o);
      }
      return out;
    }
  }

  // ---- policy: list of ops from scripts/export_demo.py
  function forward(ops, x) {
    let h = x;
    for (const op of ops) {
      if (op.op === "linear") {
        const y = new Array(op.b.length);
        for (let r = 0; r < op.b.length; r++) { let s = op.b[r]; const w = op.W[r]; for (let c = 0; c < h.length; c++) s += w[c] * h[c]; y[r] = s; }
        h = y;
      } else if (op.op === "relu") h = h.map(v => v > 0 ? v : 0);
      else if (op.op === "atanh") h = h.map((v, k) => Math.tanh(v * op.a[k]));
    }
    return h;
  }
  function policyAct(pol, obs, dt) {
    return obs.map((o, i) => forward(pol.agents[i], o.concat([dt])).map(v => clip(v, -1, 1)));
  }
  function parityError(pol) {
    let worst = 0;
    for (const v of pol.parity) {
      const a = policyAct(pol, v.obs, v.dt);
      a.forEach((ai, i) => ai.forEach((x, d) => { worst = Math.max(worst, Math.abs(x - v.act[i][d])); }));
    }
    return worst;
  }

  // ---- U3 shield (same math as cbf_shield.py)
  const SHIELD = { a1: 4, a2: 4, margin: 0.02, passes: 5 };
  function shieldConstraints(env, i) {
    const p = env.pos[i], v = env.vel[i], ri = env.radii[i], s = env.sens, dmp = env.damp, out = [];
    const drift = [-dmp * v[0], -dmp * v[1]];
    const add = (dp, dv, r, share, accO) => {
      const R = ri + r + SHIELD.margin, h = dp[0] * dp[0] + dp[1] * dp[1] - R * R, hd = 2 * (dp[0] * dv[0] + dp[1] * dv[1]);
      const a = [2 * s * dp[0], 2 * s * dp[1]];
      const b = -(2 * (dv[0] * dv[0] + dv[1] * dv[1]) + 2 * (dp[0] * (drift[0] - accO[0]) + dp[1] * (drift[1] - accO[1]))
        + (SHIELD.a1 + SHIELD.a2) * hd + SHIELD.a1 * SHIELD.a2 * h);
      out.push([a, b > 0 ? share * b : b]);
    };
    env.obstacles.forEach((o, k) => add([p[0] - o[0], p[1] - o[1]], v, env.obsR[k], 1, [0, 0]));
    for (let j = 0; j < env.n; j++) if (j !== i)
      add([p[0] - env.pos[j][0], p[1] - env.pos[j][1]], [v[0] - env.vel[j][0], v[1] - env.vel[j][1]], env.radii[j], 0.5,
        [-dmp * env.vel[j][0], -dmp * env.vel[j][1]]);
    return out;
  }
  function shield(env, actions) {
    let active = 0;
    const out = actions.map((u0, i) => {
      const cons = shieldConstraints(env, i); let u = u0.slice();
      for (let pass = 0; pass < SHIELD.passes; pass++) {
        let changed = false;
        for (const [a, b] of cons) { const aa = a[0] * a[0] + a[1] * a[1]; if (aa < 1e-12) continue;
          const slack = a[0] * u[0] + a[1] * u[1] - b; if (slack < 0) { u[0] += (-slack / aa) * a[0]; u[1] += (-slack / aa) * a[1]; changed = true; } }
        u = [clip(u[0], -1, 1), clip(u[1], -1, 1)];
        if (!changed) break;
      }
      if (Math.abs(u[0] - u0[0]) + Math.abs(u[1] - u0[1]) > 1e-9) active++;
      return u;
    });
    return { actions: out, active };
  }

  // ---- coupled oscillator (App. C.3), K and P from the build script (scipy CARE)
  function oscStep(x, u, dt) {
    const k = 1.0, b = 0.5; const y = x.slice();
    y[1] = x[1] + (-k * x[0] - b * x[1] + u[0]) * dt; y[0] = x[0] + y[1] * dt;
    y[3] = x[3] + (-k * x[2] - b * x[3] + u[1]) * dt; y[2] = x[2] + y[3] * dt;
    return y;
  }
  function oscControl(x, K, mode, alpha = 5) {
    const A = [[0, 1, 0, 0], [-1, -0.5, 0, 0], [0, 0, 0, 1], [0, 0, -1, -0.5]];
    const B = [[0, 0], [1, 0], [0, 0], [0, 1]];
    const g = [-1, 0, 1, 0], h = 0.02 - (x[0] - x[2]);
    const mv = (M, v) => M.map(r => r.reduce((s, c, j) => s + c * v[j], 0));
    let u = [-(K[0].reduce((s, c, j) => s + c * x[j], 0)), -(K[1].reduce((s, c, j) => s + c * x[j], 0))];
    const Ax = mv(A, x);
    let a, bb;
    if (mode === "first_order") { a = [0, 1].map(c => g.reduce((s, gi, r) => s + gi * B[r][c], 0)); bb = -(g.reduce((s, gi, r) => s + gi * Ax[r], 0)) - alpha * h; }
    else { const gA = [0, 1, 2, 3].map(c => g.reduce((s, gi, r) => s + gi * A[r][c], 0));
      a = [0, 1].map(c => gA.reduce((s, gi, r) => s + gi * B[r][c], 0));
      bb = -(gA.reduce((s, gi, r) => s + gi * Ax[r], 0)) - 2 * alpha * gA.reduce((s, gi, r) => s + gi * x[r], 0) - alpha * alpha * h; }
    const aa = a[0] * a[0] + a[1] * a[1];        // R-metric W = 0.01 I -> same direction as Euclidean
    if (a[0] * u[0] + a[1] * u[1] < bb && aa > 1e-12) { const tau = (bb - (a[0] * u[0] + a[1] * u[1])) / aa; u = [u[0] + tau * a[0], u[1] + tau * a[1]]; }
    return { u: [clip(u[0], -10, 10), clip(u[1], -10, 10)], degenerate: aa < 1e-12 };
  }

  function dirichletDts(r, n, total) {   // Gamma(1) = Exp(1), normalized
    const e = Array.from({ length: n }, () => -Math.log(1 - r.u()));
    const s = e.reduce((a, b) => a + b, 0); return e.map(v => v / s * total);
  }

  return { SCEN, Env, rng, forward, policyAct, parityError, shield, oscStep, oscControl, dirichletDts, clip };
})();
