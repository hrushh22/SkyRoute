// Exact port of simulate_sortie / evaluate / Solution.from_sorties (skyroute/solution.py)
// and the energy model (skyroute/energy.py).
import { groundSpeed } from './geometry.js';
import { path, routing } from './instance.js';

export const TOL = 1e-6;

export const usableWh = (spec) => spec.battery_wh * (1 - spec.reserve);
export const powerW = (spec, payload) => spec.power_coef * Math.pow(spec.empty_mass + payload, 1.5);
export const energyWh = (spec, payload, minutes) => (powerW(spec, payload) * minutes) / 60;

/** Simulate one sortie that may depart no earlier than `ready`. */
export function simulateSortie(inst, sortie, ready) {
  const spec = inst.drone;
  const tm = routing(inst).time;
  const v = [];
  let payload = 0;
  for (const c of sortie) payload += inst.demand[c - 1];
  if (payload > spec.max_payload + TOL) {
    v.push(`payload ${payload.toFixed(2)} kg > ${spec.max_payload} kg`);
  }
  const first = sortie[0];
  const depart = Math.max(ready, inst.tw[first - 1][0] - tm[0][first]);
  let t = depart, pos = 0, m = payload, energy = 0, flight = 0;
  const stops = []; // { node, arrive, start, leave } for animation and the Gantt chart
  for (const c of sortie) {
    const leg = tm[pos][c];
    t += leg;
    flight += leg;
    energy += energyWh(spec, m, leg);
    const [early, late] = inst.tw[c - 1];
    const arrive = t;
    if (t > late + TOL) v.push(`customer ${c} reached at ${t.toFixed(1)} min, window ends ${late.toFixed(1)}`);
    if (t < early) {
      energy += energyWh(spec, m, early - t);
      t = early;
    }
    const start = t;
    energy += energyWh(spec, m, spec.service_min);
    t += spec.service_min;
    stops.push({ node: c, arrive, start, leave: t });
    m -= inst.demand[c - 1];
    pos = c;
  }
  const leg = tm[pos][0];
  t += leg;
  flight += leg;
  energy += energyWh(spec, Math.max(m, 0), leg);
  if (energy > usableWh(spec) + TOL) {
    v.push(`sortie energy ${energy.toFixed(1)} Wh > usable ${usableWh(spec).toFixed(1)} Wh`);
  }
  if (t > inst.horizon + TOL) v.push(`lands at ${t.toFixed(1)} min, after horizon ${inst.horizon.toFixed(1)}`);
  return { depart, land: t, flight_min: flight, energy_wh: energy, violations: v, stops, payload };
}

/** Score routes (drone -> sorties -> customer ids) by the reference rules. */
export function evaluate(inst, routes) {
  const violations = [];
  if (routes.length > inst.n_drones) violations.push(`${routes.length} drones used, fleet has ${inst.n_drones}`);
  const seen = routes.flat(2);
  const bad = seen.filter((c) => !(c >= 1 && c <= inst.n));
  if (bad.length) {
    violations.push(`unknown customer ids ${[...new Set(bad)].sort((a, b) => a - b)}`);
    return { feasible: false, violations, flight_min: Infinity, energy_wh: Infinity, makespan: Infinity,
      n_sorties: routes.flat().length, sorties: [] };
  }
  const counts = new Array(inst.n + 1).fill(0);
  for (const c of seen) counts[c]++;
  const missing = [], twice = [];
  for (let c = 1; c <= inst.n; c++) { if (counts[c] === 0) missing.push(c); if (counts[c] > 1) twice.push(c); }
  if (missing.length) violations.push(`customers not served: [${missing}]`);
  if (twice.length) violations.push(`customers served twice: [${twice}]`);

  const sorties = [];
  let makespan = 0, flight = 0, energy = 0;
  routes.forEach((drone, k) => {
    let ready = 0;
    drone.forEach((s, si) => {
      if (!s.length) { violations.push(`drone ${k} has an empty sortie`); return; }
      const r = simulateSortie(inst, s, ready);
      for (const msg of r.violations) violations.push(`drone ${k} sortie [${s}]: ${msg}`);
      sorties.push({ ...r, drone: k, index: si, customers: s });
      ready = r.land + inst.drone.swap_min;
      makespan = Math.max(makespan, r.land);
      flight += r.flight_min;
      energy += r.energy_wh;
    });
  });
  return { feasible: violations.length === 0, violations, flight_min: flight, energy_wh: energy,
    makespan, n_sorties: sorties.length, sorties };
}

/** Assign sorties, in order, to whichever drone is ready first. */
export function fromSorties(inst, sorties) {
  const ready = new Array(inst.n_drones).fill(0);
  const routes = Array.from({ length: inst.n_drones }, () => []);
  for (const s of sorties) {
    let k = 0;
    for (let i = 1; i < ready.length; i++) if (ready[i] < ready[k]) k = i;
    const r = simulateSortie(inst, s, ready[k]);
    routes[k].push([...s]);
    ready[k] = r.land + inst.drone.swap_min;
  }
  return routes;
}

/** Keyframes [{t, p}] of one sortie flown along its obstacle-avoiding paths. */
export function sortieKeyframes(inst, sortie, res) {
  const tm = routing(inst).time;
  const frames = [{ t: res.depart, p: inst.depot }];
  let pos = 0, tNow = res.depart;
  const pushLeg = (a, b, total) => {
    const pts = path(inst, a, b);
    const dts = [];
    for (let i = 1; i < pts.length; i++) {
      const dx = pts[i][0] - pts[i - 1][0], dy = pts[i][1] - pts[i - 1][1];
      const len = Math.hypot(dx, dy);
      dts.push(len / groundSpeed(dx / len, dy / len, inst.wind, inst.drone.airspeed));
    }
    const sum = dts.reduce((s, x) => s + x, 0) || 1;
    let t = tNow;
    for (let i = 1; i < pts.length; i++) {
      t += (dts[i - 1] / sum) * total;
      frames.push({ t, p: pts[i] });
    }
  };
  for (const st of res.stops) {
    pushLeg(pos, st.node, tm[pos][st.node]);
    const p = inst.customers[st.node - 1];
    frames.push({ t: st.leave, p });
    tNow = st.leave;
    pos = st.node;
  }
  pushLeg(pos, 0, tm[pos][0]);
  return frames;
}

/** One keyframe track per drone covering all its sorties (idle at the depot in between). */
export function droneTracks(inst, ev) {
  const tracks = Array.from({ length: inst.n_drones }, () => [{ t: 0, p: inst.depot }]);
  for (const s of ev.sorties) tracks[s.drone].push(...sortieKeyframes(inst, s.customers, s));
  return tracks;
}

export function positionAt(track, t) {
  if (t <= track[0].t) return track[0].p;
  for (let i = 1; i < track.length; i++) {
    if (t <= track[i].t) {
      const a = track[i - 1], b = track[i];
      const f = b.t > a.t ? (t - a.t) / (b.t - a.t) : 1;
      return [a.p[0] + (b.p[0] - a.p[0]) * f, a.p[1] + (b.p[1] - a.p[1]) * f];
    }
  }
  return track[track.length - 1].p;
}
