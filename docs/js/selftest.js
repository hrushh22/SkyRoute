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

  // neural policy: absent files are reported
  const absent = new NeuralPolicy();
  const loaded = await absent.tryLoad('model-absent/');
  check('absent model reports "neural model not loaded yet"',
    !loaded && absent.status === 'neural model not loaded yet', absent.status);

  // JS port of the torch environment and decoder against the untrained-policy fixture
  const modelUrl = new URLSearchParams(location.search).get('model');
  if (fx.neural && modelUrl) await neuralParity(fx.neural, modelUrl.endsWith('/') ? modelUrl : `${modelUrl}/`);
  else out.appendChild(Object.assign(document.createElement('div'),
    { textContent: 'SKIP neural parity (open test.html?model=URL_OF_ONNX_FOLDER)' }));
}

async function neuralParity(nf, url) {
  const inst = makeInstance(nf.instance);
  const nn = new NeuralPolicy();
  const ok = await nn.tryLoad(url);
  check(`neural model loads from ${url}`, ok, nn.error || nn.status);
  if (!ok) return;
  const res = await nn.decode(inst, { pomo: nf.pomo, record: nf.records.length });
  const rolls = res.rollouts[0];
  let same = rolls.length === nf.actions.length;
  rolls.forEach((r, p) => { if (JSON.stringify(r.actions) !== JSON.stringify(nf.actions[p])) same = false; });
  check(`JS greedy action sequences equal torch for all ${nf.pomo} POMO rollouts`, same,
    JSON.stringify(rolls.map((r) => r.actions)));
  const rd = Math.max(...rolls.map((r, p) => Math.abs(r.reward - nf.reward[p])));
  maxErr.reward = rd;
  check(`rollout rewards match torch (max diff ${rd.toExponential(1)})`, rd < 1e-6, String(rd));
  let lpErr = 0, ctxErr = 0, maskOk = true;
  nf.records.forEach((rec, i) => {
    const t = res.trace[i];
    rec.logp.forEach((v, j) => { if (rec.mask[j]) lpErr = Math.max(lpErr, Math.abs(v - t.logp[j])); });
    rec.ctx.forEach((v, j) => { ctxErr = Math.max(ctxErr, Math.abs(v - t.ctx[j])); });
    if (JSON.stringify(rec.mask) !== JSON.stringify(t.mask) || rec.cur !== t.cur) maskOk = false;
  });
  maxErr.logp = lpErr; maxErr.ctx = ctxErr;
  check(`log-probs of the first ${nf.records.length} steps match torch (max abs diff ${lpErr.toExponential(1)}, limit 1e-3)`,
    lpErr < 1e-3, String(lpErr));
  check(`decoder context equals torch (max diff ${ctxErr.toExponential(1)})`, ctxErr < 1e-6, String(ctxErr));
  check('feasibility masks and current nodes equal torch', maskOk, 'mask mismatch');
  const routes = await nn.solve(inst, { pomo: nf.pomo });
  const ev = evaluate(inst, routes);
  check(`neural routes evaluate: feasible=${ev.feasible} flight=${ev.flight_min.toFixed(2)} min`,
    ev.violations.every((v) => !v.includes('not served') && !v.includes('twice')), ev.violations.join('; '));
  const aug = await nn.decode(inst, { pomo: 4, augment: true });
  check(`x8 augmentation runs (${aug.rollouts.length} copies, best reward ${aug.best.reward.toFixed(2)})`,
    aug.rollouts.length === 8, '');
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
