// Port of skyroute/rl/env.py (DroneEnv) for one instance and P rollouts, plus the model input
// builders of skyroute/rl/model.py (`features`). Float64 state, exactly like the Python env.
import { routing } from './instance.js';

const TOL = 1e-6;
export const N_CONTEXT = 7;

const pwFn = (spec) => (m) => (spec.power_coef * Math.pow(spec.empty_mass + m, 1.5)) / 60;

export function maxSortieLen(inst) {
  const dmin = Math.min(...inst.demand);
  return Math.min(inst.n, Math.floor((inst.drone.max_payload + TOL) / dmin) + 1);
}

/** Model inputs for one instance. `sym` is a list of 2x2 matrices (one input row each). */
export function buildFeatures(inst, sym = null) {
  const spec = inst.drone;
  const T = routing(inst).time;
  const pts = [inst.depot, ...inst.customers];
  const N = pts.length, n = N - 1, h = inst.horizon;
  let lox = Infinity, loy = Infinity, hix = -Infinity, hiy = -Infinity;
  for (const p of pts) { lox = Math.min(lox, p[0]); loy = Math.min(loy, p[1]); hix = Math.max(hix, p[0]); hiy = Math.max(hiy, p[1]); }
  const scale = Math.max(Math.max(hix - lox, hiy - loy), 1e-6);
  let tmax = 0;
  for (const row of T) for (const x of row) tmax = Math.max(tmax, x);
  tmax = Math.max(tmax, 1e-6);
  const demand = [0, ...inst.demand];
  const tw = [[0, h], ...inst.tw];
  const rows = sym ? sym.length : 1;
  const node = new Float32Array(rows * N * 10);
  const edge = new Float32Array(rows * N * N * 2);
  const glob = new Float32Array(rows * 4);
  const endurance = (usable(spec) * 60) / (spec.power_coef * Math.pow(spec.empty_mass + spec.max_payload, 1.5));
  let rt = 0;
  for (let i = 1; i < N; i++) rt += T[0][i] + T[i][0];
  const roundTrip = Math.max(rt / n, 1e-6);
  const wind = [inst.wind[0] / spec.airspeed, inst.wind[1] / spec.airspeed];
  for (let a = 0; a < rows; a++) {
    const m = sym ? sym[a] : null;
    let w = wind;
    if (m && rows > 1) w = [m[0][0] * wind[0] + m[0][1] * wind[1], m[1][0] * wind[0] + m[1][1] * wind[1]];
    for (let i = 0; i < N; i++) {
      let x = (pts[i][0] - lox) / scale - 0.5, y = (pts[i][1] - loy) / scale - 0.5;
      if (m && rows > 1) [x, y] = [m[0][0] * x + m[0][1] * y, m[1][0] * x + m[1][1] * y];
      const o = (a * N + i) * 10;
      node[o] = x + 0.5; node[o + 1] = y + 0.5;
      node[o + 2] = demand[i] / spec.max_payload;
      node[o + 3] = tw[i][0] / h; node[o + 4] = tw[i][1] / h;
      node[o + 5] = T[0][i] / h; node[o + 6] = T[i][0] / h;
      node[o + 7] = T[0][i] / tmax; node[o + 8] = T[i][0] / tmax;
      node[o + 9] = i === 0 ? 1 : 0;
      for (let j = 0; j < N; j++) {
        const e = ((a * N + i) * N + j) * 2;
        edge[e] = T[i][j] / h; edge[e + 1] = T[i][j] / tmax;
      }
    }
    glob[a * 4] = w[0]; glob[a * 4 + 1] = w[1];
    glob[a * 4 + 2] = inst.n_drones / n;
    glob[a * 4 + 3] = endurance / roundTrip;
  }
  return { node, edge, glob, rows, N };
}

const usable = (spec) => spec.battery_wh * (1 - spec.reserve);

export class RolloutEnv {
  constructor(inst, P, penaltyFactor = 2) {
    this.inst = inst;
    this.spec = inst.drone;
    this.N = inst.n + 1;
    this.n = inst.n;
    this.P = P;
    this.T = routing(inst).time;
    this.demand = [0, ...inst.demand];
    this.early = [0, ...inst.tw.map((t) => t[0])];
    this.late = [inst.horizon, ...inst.tw.map((t) => t[1])];
    this.L = maxSortieLen(inst);
    this.K = inst.n_drones;
    this.pw = pwFn(this.spec);
    let rt = 0;
    for (let j = 1; j < this.N; j++) rt = Math.max(rt, this.T[0][j] + this.T[j][0]);
    this.penalty = penaltyFactor * rt;
    this.r = Array.from({ length: P }, () => this.fresh());
    this.r.forEach((s) => this.update(s));
  }

  fresh() {
    return {
      served: new Uint8Array(this.N), ready: new Float64Array(this.K), drone: 0, open: false, cur: 0,
      t: 0, payload: 0, segMass: new Float64Array(this.L), segTau: new Float64Array(this.L), nseg: 0,
      flight: 0, nLeft: this.n, done: false, failed: false, unserved: 0, actions: [],
      mask: new Uint8Array(this.N), cand: null,
    };
  }

  candidates(s) {
    const { spec, N, T } = this;
    let k = 0;
    for (let i = 1; i < this.K; i++) if (s.ready[i] < s.ready[k]) k = i;
    const rdy = s.ready[k];
    const leg = new Float64Array(N), wait = new Float64Array(N), finish = new Float64Array(N);
    const energy = new Float64Array(N), ok = new Uint8Array(N);
    for (let j = 1; j < N; j++) {
      const d = this.demand[j];
      const tOut = T[0][j];
      let a, l;
      if (s.open) { l = T[s.cur][j]; a = s.t + l; } else { l = tOut; a = Math.max(rdy, this.early[j] - tOut) + tOut; }
      const w = Math.max(this.early[j] - a, 0);
      const fin = Math.max(a, this.early[j]) + spec.service_min;
      const back = T[j][0];
      let prev = 0;
      for (let q = 0; q < this.L; q++) prev += this.pw(s.segMass[q] + d) * s.segTau[q];
      const en = prev + this.pw(d) * (l + w + spec.service_min) + this.pw(0) * back;
      leg[j] = l; wait[j] = w; finish[j] = fin; energy[j] = en;
      ok[j] = !s.served[j] && s.payload + d <= spec.max_payload + TOL && a <= this.late[j] + TOL
        && en <= usable(spec) + TOL && fin + back <= this.inst.horizon + TOL && s.nseg < this.L ? 1 : 0;
    }
    return { k, leg, wait, finish, energy, ok };
  }

  update(s) {
    const c = this.candidates(s);
    const anyOk = c.ok.some((x) => x);
    const complete = !s.done && !s.open && s.nLeft === 0;
    const fail = !s.done && !s.open && s.nLeft > 0 && !anyOk;
    if (fail) { s.unserved = s.nLeft; s.failed = true; }
    if (complete || fail) s.done = true;
    for (let j = 1; j < this.N; j++) s.mask[j] = s.done ? 0 : c.ok[j];
    s.mask[0] = (s.open && !s.done) || s.done ? 1 : 0;
    s.cand = c;
  }

  get allDone() { return this.r.every((s) => s.done); }

  step(p, action) {
    const s = this.r[p], spec = this.spec;
    if (s.done) return;
    if (!s.mask[action]) throw new Error('masked action taken');
    const c = s.cand;
    s.actions.push(action);
    if (action === 0) {
      const back = this.T[s.cur][0];
      const land = s.t + back;
      s.ready[s.drone] = land + spec.swap_min;
      s.flight += back;
      s.open = false; s.cur = 0; s.t = 0; s.payload = 0; s.nseg = 0;
      s.segMass.fill(0); s.segTau.fill(0);
    } else {
      const j = action, d = this.demand[j];
      if (!s.open) s.drone = c.k;
      for (let q = 0; q < s.nseg; q++) s.segMass[q] += d;
      s.segMass[s.nseg] = d;
      s.segTau[s.nseg] = c.leg[j] + c.wait[j] + spec.service_min;
      s.nseg++;
      s.payload += d;
      s.served[j] = 1;
      s.cur = j; s.t = c.finish[j];
      s.flight += c.leg[j];
      s.nLeft--;
      s.open = true;
    }
    this.update(s);
  }

  /** Index of the forced first customer of rollout p. */
  pomoStart(p) {
    const s = this.r[p];
    const start = (p % this.n) + 1;
    if (s.mask[start]) return start;
    const first = s.mask.findIndex((x) => x);
    return first < 0 ? 0 : first;
  }

  context(p) {
    const s = this.r[p], spec = this.spec, h = this.inst.horizon;
    let k = 0;
    for (let i = 1; i < this.K; i++) if (s.ready[i] < s.ready[k]) k = i;
    const time = s.open ? s.t : s.ready[k];
    let earliest = Infinity;
    for (let i = 0; i < this.K; i++) {
      if (s.open && i === s.drone) continue;
      earliest = Math.min(earliest, s.ready[i]);
    }
    if (!Number.isFinite(earliest)) earliest = time;
    let eUsed = 0;
    if (s.open) {
      for (let q = 0; q < this.L; q++) eUsed += this.pw(s.segMass[q]) * s.segTau[q];
      eUsed += this.pw(0) * this.T[s.cur][0];
    }
    const clamp = (x) => Math.min(2, Math.max(0, x));
    return [
      (spec.max_payload - s.payload) / spec.max_payload, clamp(time / h), eUsed / usable(spec),
      clamp(earliest / h), s.open ? 1 : 0, s.nLeft / this.n, s.nseg / this.L,
    ];
  }

  reward(p) {
    const s = this.r[p];
    return -(s.flight + (s.failed ? this.penalty * s.unserved : 0));
  }

  sorties(p) {
    const out = [];
    let cur = [];
    for (const a of this.r[p].actions) {
      if (a === 0) { if (cur.length) out.push(cur); cur = []; } else cur.push(a);
    }
    if (cur.length) out.push(cur);
    return out;
  }
}
