// Parity checks of the JS port against Python fixtures. Results are written into the DOM.
import { makeInstance, routing } from './instance.js';
import { evaluate } from './sim.js';
import { greedy, localSearch } from './solvers.js';
import { latLonToLocal, localToLatLon, sortiePlan } from './qgc.js';
import { NeuralPolicy } from './model.js';
import { pointInside } from './geometry.js';

const out = document.getElementById('out');
let passed = 0, failed = 0, maxErr = { time: 0, dist: 0, flight: 0, energy: 0, makespan: 0, plan: 0 };

function check(name, ok, detail = '') {
  if (ok) passed++; else failed++;
  const line = document.createElement('div');
  line.className = ok ? 'pass' : 'fail';
  line.textContent = `${ok ? 'PASS' : 'FAIL'} ${name}${ok ? '' : ': ' + detail}`;
  out.appendChild(line);
}
const near = (a, b, tol) => Math.abs(a - b) <= tol;

async function main() {
  const fx = await (await fetch('data/fixtures.json')).json();
  for (const c of fx.cases) {
    const inst = makeInstance(c.instance);
    const tag = inst.name;
    const r = routing(inst);
    let et = 0, ed = 0;
    for (let i = 0; i < r.time.length; i++) {
      for (let j = 0; j < r.time.length; j++) {
        et = Math.max(et, Math.abs(r.time[i][j] - c.time[i][j]));
        ed = Math.max(ed, Math.abs(r.dist[i][j] - c.dist[i][j]));
      }
    }
    maxErr.time = Math.max(maxErr.time, et); maxErr.dist = Math.max(maxErr.dist, ed);
    check(`${tag}: fastest-path times match scipy (max err ${et.toExponential(1)} min)`, et < 1e-6, String(et));
    check(`${tag}: shortest distances match scipy (max err ${ed.toExponential(1)} km)`, ed < 1e-6, String(ed));

    for (const s of c.solutions) {
      const ev = evaluate(inst, s.routes);
      const p = s.eval;
      const df = Math.abs(ev.flight_min - p.flight_min), de = Math.abs(ev.energy_wh - p.energy_wh);
      const dm = Math.abs(ev.makespan - p.makespan);
      maxErr.flight = Math.max(maxErr.flight, df); maxErr.energy = Math.max(maxErr.energy, de);
      maxErr.makespan = Math.max(maxErr.makespan, dm);
      let sortieOk = ev.sorties.length === p.sorties.length;
      let detail = '';
      if (sortieOk) {
        ev.sorties.forEach((x, i) => {
          const q = p.sorties[i];
          const e = [Math.abs(x.depart - q.depart), Math.abs(x.land - q.land),
            Math.abs(x.flight_min - q.flight_min), Math.abs(x.energy_wh - q.energy_wh)];
          maxErr.energy = Math.max(maxErr.energy, e[3]);
          if (Math.max(...e) > 1e-6 || x.violations.length !== q.n_violations) {
            sortieOk = false; detail = `sortie ${i}: ${e.join(',')}`;
          }
        });
      }
      check(
        `${tag}/${s.name}: feasible=${p.feasible} flight=${p.flight_min.toFixed(3)} min energy=${p.energy_wh.toFixed(2)} Wh`,
        ev.feasible === p.feasible && df < 1e-6 && de < 1e-6 && dm < 1e-6 && sortieOk
          && ev.violations.length === p.n_violations && ev.n_sorties === p.n_sorties,
        `js feasible=${ev.feasible} flight=${ev.flight_min} energy=${ev.energy_wh} ${detail}`,
      );
      if (s.is_greedy) {
        const g = await greedy(inst);
        check(`${tag}: JS greedy reproduces the Python greedy routes`,
          JSON.stringify(g) === JSON.stringify(s.routes), JSON.stringify(g));
        const t0 = performance.now();
        const ls = localSearch(inst, g, { budgetMs: 800 });
        const e1 = evaluate(inst, g), e2 = evaluate(inst, ls);
        check(`${tag}: local search keeps feasibility and never worsens (${e1.flight_min.toFixed(1)} -> ${e2.flight_min.toFixed(1)} min, ${(performance.now() - t0).toFixed(0)} ms)`,
          (!e1.feasible || e2.feasible) && e2.flight_min <= e1.flight_min + 1e-9
            && e2.violations.length <= e1.violations.length, JSON.stringify([e1.feasible, e2.feasible]));
      }
    }

    // QGroundControl plan parity
    const plan = sortiePlan(inst, c.plan.sortie);
    const ref = c.plan.plan;
    const a = plan.mission.items, b = ref.mission.items;
    let ok = a.length === b.length;
    let worst = 0;
    if (ok) {
      a.forEach((it, i) => {
        if (it.command !== b[i].command || it.doJumpId !== b[i].doJumpId) ok = false;
        it.params.forEach((v, k) => {
          const w = b[i].params[k];
          if (v === null || w === null) { if (v !== w) ok = false; } else worst = Math.max(worst, Math.abs(v - w));
        });
      });
    }
    maxErr.plan = Math.max(maxErr.plan, worst);
    check(`${tag}: .plan export matches Python (${a.length} items, max param diff ${worst.toExponential(1)})`,
      ok && worst < 1e-9 && plan.geoFence.polygons.length === ref.geoFence.polygons.length, `${a.length} vs ${b.length}`);
    const wps = a.filter((it) => [16, 19, 22].includes(it.command))
      .map((it) => latLonToLocal([it.params[4], it.params[5]], inst.origin));
    check(`${tag}: exported waypoints stay outside every zone`,
      wps.every((w) => inst.zones.every((z) => !pointInside(w, z))), 'waypoint inside zone');
  }

  // projection round trip
  let worstProj = 0;
  for (const origin of [[32.7157, -117.1611], [60, 10], [-33.9, 151.2]]) {
    for (let i = 0; i < 200; i++) {
      const p = [Math.sin(i * 12.9898) * 20, Math.cos(i * 78.233) * 20];
      const q = latLonToLocal(localToLatLon(p, origin), origin);
      worstProj = Math.max(worstProj, Math.hypot(q[0] - p[0], q[1] - p[1]) * 1000);
    }
  }
  check(`projection round trip error ${worstProj.toExponential(1)} m (< 1 m)`, worstProj < 1, String(worstProj));

  // neural policy: absent files are reported, and decoding works against a mock runtime
  const absent = new NeuralPolicy();
  const loaded = await absent.tryLoad('model/');
  check('absent model reports "neural model not loaded yet"',
    !loaded && absent.status === 'neural model not loaded yet', absent.status);

  const inst0 = makeInstance(fx.cases[1].instance);
  class FakeTensor { constructor(type, data, dims) { this.type = type; this.data = data; this.dims = dims; } }
  const seenInputs = {};
  const mock = new NeuralPolicy();
  mock.ort = { Tensor: FakeTensor };
  mock.ready = true;
  mock.contract = {
    encoder: { file: 'e' }, decoder: { file: 'd', output: 'logp' },
    features: { node: ['is_depot', 'x', 'y', 'demand'], globals: ['wind_x', 'wind_y'], context: ['payload_left', 'energy_left'] },
  };
  mock.encoder = {
    inputNames: ['node_feats', 'time', 'globals'],
    run: async (f) => { Object.assign(seenInputs, { enc: Object.fromEntries(Object.entries(f).map(([k, v]) => [k, v.dims])) });
      return { emb: new FakeTensor('float32', new Float32Array(1), [1, 1, 1]) }; },
  };
  mock.decoder = {
    inputNames: ['emb', 'context', 'mask'], outputNames: ['logp'],
    run: async (f) => {
      Object.assign(seenInputs, { dec: Object.fromEntries(Object.entries(f).map(([k, v]) => [k, v.dims])) });
      const m = f.mask.data, lp = new Float32Array(m.length);
      for (let i = 0; i < m.length; i++) lp[i] = m[i] ? -i : -1e9; // prefers the lowest feasible index
      return { logp: { data: lp } };
    },
  };
  const nr = await mock.solve(inst0);
  const nev = evaluate(inst0, nr);
  const nn = inst0.n + 1;
  check('mock neural decode serves every customer once',
    nev.violations.every((v) => !v.includes('not served') && !v.includes('twice')), nev.violations.join('; '));
  check(`neural tensors follow the contract shapes ${JSON.stringify(seenInputs.dec)}`,
    JSON.stringify(seenInputs.enc.node_feats) === JSON.stringify([1, nn, 4])
    && JSON.stringify(seenInputs.enc.time) === JSON.stringify([1, nn, nn])
    && JSON.stringify(seenInputs.enc.globals) === JSON.stringify([1, 2])
    && JSON.stringify(seenInputs.dec.mask) === JSON.stringify([1, nn])
    && JSON.stringify(seenInputs.dec.context) === JSON.stringify([1, 2]), JSON.stringify(seenInputs));
}

try {
  await main();
} catch (e) {
  check('self-test ran without exception', false, String(e && e.stack || e));
}
const total = passed + failed;
const sum = document.getElementById('summary');
sum.textContent = failed === 0 ? `PASS ${passed}/${total}` : `FAIL ${failed} of ${total}`;
sum.className = failed === 0 ? 'pass' : 'fail';
document.title = sum.textContent;
const stats = document.createElement('div');
stats.id = 'maxerr';
stats.textContent = `max errors: ${JSON.stringify(maxErr)}`;
out.appendChild(stats);
