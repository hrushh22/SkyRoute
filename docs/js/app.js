// SkyRoute demo: sandbox and city modes, solvers, results panel, animation and .plan download.
import { makeInstance, path as pathOf, routing } from './instance.js';
import { regularPolygon, pointInside } from './geometry.js';
import { droneTracks, evaluate, positionAt, usableWh } from './sim.js';
import { greedy, localSearch } from './solvers.js';
import { NeuralPolicy } from './model.js';
import { exportPlans, localToLatLon, DEFAULT_ORIGIN } from './qgc.js';

const AREA = 10; // km, sandbox frame
const COLORS = ['#4cc9f0', '#f72585', '#b5e48c', '#ffb703', '#b388eb', '#2ec4b6', '#ff7f50', '#e8e8e8'];
const $ = (id) => document.getElementById(id);
const params = new URLSearchParams(location.search);

const state = {
  mode: 'sandbox',
  sandbox: { depot: [5, 5], customers: [], zones: [] }, // customers: { p: [x, y], kg }
  cityBase: null, cities: [],
  inst: null,
  results: [], active: -1,
  tool: 'add',
  tracks: null, t: 0, playing: true,
};
const neural = new NeuralPolicy();
let mapView = null, svgView = null;

// ---------- helpers ----------
function toast(msg) {
  const t = $('toast');
  t.textContent = msg; t.hidden = false;
  clearTimeout(toast.h);
  toast.h = setTimeout(() => { t.hidden = true; }, 3500);
}
const fmt = (x, d = 1) => (Number.isFinite(x) ? x.toFixed(d) : '—');
const svgEl = (tag, attrs = {}, parent = null) => {
  const e = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (parent) parent.appendChild(e);
  return e;
};
function mulberry32(a) {
  return () => { a |= 0; a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}

// ---------- scenario -> instance ----------
function windVector() {
  const speed = Number($('windSpeed').value) / 60; // km/h -> km/min
  const to = ((Number($('windDir').value) + 180) * Math.PI) / 180; // compass angle the wind blows toward
  return [speed * Math.sin(to), speed * Math.cos(to)];
}

function buildInstance() {
  const nd = Number($('drones').value);
  const wind = windVector();
  if (state.mode === 'city') {
    if (!state.cityBase) throw new Error('no city loaded');
    return makeInstance({ ...state.cityBase, n_drones: nd, wind });
  }
  const sb = state.sandbox;
  const deadline = Number($('deadline').value);
  return makeInstance({
    name: 'sandbox', depot: sb.depot, customers: sb.customers.map((c) => c.p),
    demand: sb.customers.map((c) => c.kg), tw: sb.customers.map(() => [0, deadline]),
    zones: sb.zones, wind, n_drones: nd, horizon: 240, origin: null,
  });
}

function refreshInstance({ keepResults = false } = {}) {
  try {
    const inst = buildInstance();
    if (inst.n) routing(inst); // fail early when a drop-off is walled in
    state.inst = inst;
  } catch (e) {
    toast(String(e.message || e));
    return false;
  }
  if (!keepResults) clearResults();
  draw();
  return true;
}

function clearResults() {
  state.results = []; state.active = -1; state.tracks = null;
  renderResults();
  $('player').hidden = true;
  $('status').textContent = state.inst && state.inst.n ? 'Settings changed. Press Solve.' : 'Add drop-offs and press Solve.';
}

// ---------- views ----------
class SvgView {
  constructor(svg) {
    this.svg = svg;
    this.dronesG = null;
  }
  y(v) { return AREA - v; }
  draw(inst, ev, edit) {
    const s = this.svg;
    s.replaceChildren();
    svgEl('rect', { x: 0, y: 0, width: AREA, height: AREA, fill: '#0f1b2b' }, s);
    for (let i = 0; i <= AREA; i++) {
      svgEl('line', { x1: i, y1: 0, x2: i, y2: AREA, stroke: '#1b2c42', 'stroke-width': 0.02 }, s);
      svgEl('line', { x1: 0, y1: i, x2: AREA, y2: i, stroke: '#1b2c42', 'stroke-width': 0.02 }, s);
    }
    for (let i = 2; i < AREA; i += 2) {
      const t1 = svgEl('text', { x: i, y: AREA - 0.08, fill: '#4d6580', 'font-size': 0.24, 'text-anchor': 'middle' }, s);
      t1.textContent = `${i} km`;
    }
    for (const z of inst.zones) {
      svgEl('polygon', { points: z.map((p) => `${p[0]},${this.y(p[1])}`).join(' '), fill: 'rgba(255,90,110,.28)',
        stroke: '#ff5a6e', 'stroke-width': 0.04, 'stroke-dasharray': '0.15 0.08' }, s);
    }
    const owner = new Map();
    if (ev) {
      for (const so of ev.sorties) {
        const pts = [0, ...so.customers, 0];
        const poly = [];
        for (let i = 0; i + 1 < pts.length; i++) {
          const seg = edit.path(pts[i], pts[i + 1]);
          poly.push(...(i ? seg.slice(1) : seg));
        }
        svgEl('polyline', { points: poly.map((p) => `${p[0]},${this.y(p[1])}`).join(' '), fill: 'none',
          stroke: COLORS[so.drone % COLORS.length], 'stroke-width': 0.07, 'stroke-linejoin': 'round',
          'stroke-linecap': 'round', opacity: 0.9 }, s);
        for (const c of so.customers) owner.set(c, so.drone);
      }
    }
    inst.customers.forEach((p, i) => {
      const col = owner.has(i + 1) ? COLORS[owner.get(i + 1) % COLORS.length] : '#e7f0fa';
      svgEl('circle', { cx: p[0], cy: this.y(p[1]), r: 0.17, fill: col, stroke: '#0b121c', 'stroke-width': 0.04 }, s);
      const t = svgEl('text', { x: p[0], y: this.y(p[1]) + 0.08, 'text-anchor': 'middle', 'font-size': 0.22,
        'font-weight': 700, fill: '#06121b', 'pointer-events': 'none' }, s);
      t.textContent = i + 1;
    });
    svgEl('rect', { x: inst.depot[0] - 0.2, y: this.y(inst.depot[1]) - 0.2, width: 0.4, height: 0.4, rx: 0.07,
      fill: '#ffc857', stroke: '#0b121c', 'stroke-width': 0.04 }, s);
    const h = svgEl('text', { x: inst.depot[0], y: this.y(inst.depot[1]) + 0.09, 'text-anchor': 'middle',
      'font-size': 0.26, 'font-weight': 800, fill: '#241a00', 'pointer-events': 'none' }, s);
    h.textContent = 'D';
    this.drawWind(inst);
    this.previewG = svgEl('g', {}, s);
    this.dronesG = svgEl('g', { 'pointer-events': 'none' }, s);
    this.drones = [];
  }
  drawWind(inst) {
    const sp = Math.hypot(inst.wind[0], inst.wind[1]) * 60;
    const g = svgEl('g', { transform: 'translate(9.1 0.9)' }, this.svg);
    svgEl('circle', { r: 0.7, fill: 'rgba(11,18,28,.7)', stroke: '#25354b', 'stroke-width': 0.03 }, g);
    if (sp > 0.5) {
      const ang = (Math.atan2(inst.wind[0], inst.wind[1]) * 180) / Math.PI; // compass, toward
      svgEl('path', { d: 'M0 -0.5 L0.22 0.2 L0 0.05 L-0.22 0.2 Z', fill: '#4cc9f0', transform: `rotate(${ang})` }, g);
    }
    const t = svgEl('text', { y: 0.95, 'text-anchor': 'middle', 'font-size': 0.24, fill: '#8ea3ba' }, g);
    t.textContent = `${sp.toFixed(0)} km/h`;
  }
  setDrones(pos) {
    if (!this.dronesG) return;
    if (this.drones.length !== pos.length) {
      this.dronesG.replaceChildren();
      this.drones = pos.map((_, k) => svgEl('circle', { r: 0.2, fill: COLORS[k % COLORS.length], stroke: '#fff',
        'stroke-width': 0.06 }, this.dronesG));
    }
    pos.forEach((p, k) => { this.drones[k].setAttribute('cx', p[0]); this.drones[k].setAttribute('cy', this.y(p[1])); });
  }
  clearDrones() { this.dronesG?.replaceChildren(); this.drones = []; }
  preview(shape) {
    this.previewG.replaceChildren();
    if (!shape) return;
    const a = { fill: 'rgba(255,200,87,.2)', stroke: '#ffc857', 'stroke-width': 0.04, 'stroke-dasharray': '0.12 0.08' };
    if (shape.type === 'circle') svgEl('circle', { cx: shape.c[0], cy: this.y(shape.c[1]), r: shape.r, ...a }, this.previewG);
    else svgEl('rect', { x: shape.x0, y: this.y(shape.y1), width: shape.x1 - shape.x0, height: shape.y1 - shape.y0, ...a }, this.previewG);
  }
  toKm(e) {
    const pt = this.svg.createSVGPoint();
    pt.x = e.clientX; pt.y = e.clientY;
    const q = pt.matrixTransform(this.svg.getScreenCTM().inverse());
    return [q.x, AREA - q.y];
  }
}

class MapView {
  constructor(el) {
    this.map = L.map(el, { zoomControl: true, attributionControl: true });
    L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png', {
      maxZoom: 19, attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors',
    }).addTo(this.map);
    this.layer = L.layerGroup().addTo(this.map);
    this.droneLayer = L.layerGroup().addTo(this.map);
    this.drones = [];
    this.fitted = null;
  }
  draw(inst, ev, edit) {
    const o = inst.origin || DEFAULT_ORIGIN;
    const ll = (p) => localToLatLon(p, o);
    this.o = o;
    this.layer.clearLayers();
    this.droneLayer.clearLayers();
    this.drones = [];
    for (const z of inst.zones) {
      L.polygon(z.map(ll), { color: '#ff5a6e', weight: 2, fillOpacity: 0.3, dashArray: '6 4' }).addTo(this.layer)
        .bindTooltip('No-fly zone');
    }
    const owner = new Map();
    if (ev) {
      for (const so of ev.sorties) {
        const pts = [0, ...so.customers, 0];
        const poly = [];
        for (let i = 0; i + 1 < pts.length; i++) {
          const seg = edit.path(pts[i], pts[i + 1]);
          poly.push(...(i ? seg.slice(1) : seg));
        }
        L.polyline(poly.map(ll), { color: COLORS[so.drone % COLORS.length], weight: 4, opacity: 0.9 }).addTo(this.layer);
        for (const c of so.customers) owner.set(c, so.drone);
      }
    }
    inst.customers.forEach((p, i) => {
      const col = owner.has(i + 1) ? COLORS[owner.get(i + 1) % COLORS.length] : '#e7f0fa';
      L.marker(ll(p), { icon: L.divIcon({ className: '', iconSize: [22, 22],
        html: `<div class="pin" style="background:${col}">${i + 1}</div>` }) })
        .addTo(this.layer).bindTooltip(`Drop-off ${i + 1}: ${inst.demand[i]} kg, window ${inst.tw[i][0].toFixed(0)}-${inst.tw[i][1].toFixed(0)} min`);
    });
    L.marker(ll(inst.depot), { icon: L.divIcon({ className: '', iconSize: [22, 22], html: '<div class="pin depot">D</div>' }) })
      .addTo(this.layer).bindTooltip('Depot');
    const key = inst.name + inst.n;
    if (this.fitted !== key) {
      const pts = [inst.depot, ...inst.customers, ...inst.zones.flat()].map(ll);
      this.map.fitBounds(L.latLngBounds(pts).pad(0.1));
      this.fitted = key;
    }
  }
  setDrones(pos) {
    if (this.drones.length !== pos.length) {
      this.droneLayer.clearLayers();
      this.drones = pos.map((_, k) => L.marker([0, 0], { interactive: false, icon: L.divIcon({ className: '', iconSize: [16, 16],
        html: `<div class="drone-dot" style="background:${COLORS[k % COLORS.length]}"></div>` }) }).addTo(this.droneLayer));
    }
    pos.forEach((p, k) => this.drones[k].setLatLng(localToLatLon(p, this.o)));
  }
  clearDrones() { this.droneLayer.clearLayers(); this.drones = []; }
}

const view = () => (state.mode === 'city' ? mapView : svgView);
const ensureEdit = () => ({ path: (a, b) => pathOf(state.inst, a, b) });

function draw() {
  const inst = state.inst;
  if (!inst) return;
  const res = state.results[state.active];
  view().draw(inst, res ? res.ev : null, ensureEdit());
  const legend = $('legend');
  legend.replaceChildren();
  if (res) {
    for (let k = 0; k < inst.n_drones; k++) {
      const s = document.createElement('span');
      s.innerHTML = `<i style="background:${COLORS[k % COLORS.length]}"></i>Drone ${k + 1}`;
      legend.appendChild(s);
    }
    state.tracks = droneTracks(inst, res.ev);
    updateDrones();
  } else {
    state.tracks = null;
  }
}

// ---------- animation ----------
let last = 0;
function updateDrones() {
  const res = state.results[state.active];
  if (!res || !state.tracks) return;
  view().setDrones(state.tracks.map((tr) => positionAt(tr, state.t)));
  $('clock').textContent = `t = ${state.t.toFixed(0)} min`;
  $('scrub').value = state.t;
  document.querySelectorAll('.gcursor').forEach((c) => {
    c.style.left = `${Math.min(100, (state.t / state.inst.horizon) * 100)}%`;
  });
}
function tick(ts) {
  const dt = Math.min(0.1, (ts - last) / 1000);
  last = ts;
  const res = state.results[state.active];
  if (res && state.playing) {
    state.t += dt * Number($('speed').value);
    if (state.t > res.ev.makespan + 4) state.t = 0;
    updateDrones();
  }
  requestAnimationFrame(tick);
}
requestAnimationFrame(tick);

// ---------- solving ----------
async function solve() {
  const inst = state.inst;
  if (!inst || !inst.n) { toast('Add at least one drop-off first.'); return; }
  const btn = $('solveBtn');
  btn.disabled = true;
  $('status').textContent = 'Solving…';
  await new Promise((r) => setTimeout(r, 30));
  const results = [];
  try {
    let t0 = performance.now();
    const g = await greedy(inst);
    results.push({ name: 'Greedy', routes: g, ms: performance.now() - t0 });
    t0 = performance.now();
    const ls = localSearch(inst, g, { budgetMs: 1500 });
    results.push({ name: 'Local search', routes: ls, ms: performance.now() - t0 + results[0].ms });
    if (neural.ready) {
      t0 = performance.now();
      try {
        results.push({ name: 'Neural policy', routes: await neural.solve(inst), ms: performance.now() - t0 });
      } catch (e) { toast(`Neural policy failed: ${e.message}`); }
    }
  } catch (e) {
    toast(String(e.message || e));
  }
  for (const r of results) r.ev = evaluate(inst, r.routes);
  state.results = results;
  let best = -1;
  results.forEach((r, i) => {
    const b = results[best];
    if (best < 0 || (r.ev.feasible && !b.ev.feasible)
      || (r.ev.feasible === b.ev.feasible && (r.ev.violations.length < b.ev.violations.length
        || (r.ev.violations.length === b.ev.violations.length && r.ev.flight_min < b.ev.flight_min - 1e-9)))) best = i;
  });
  state.active = best;
  state.t = Number(params.get('t') ?? 0);
  if (params.has('t')) state.playing = false;
  btn.disabled = false;
  const b = results[best];
  $('status').textContent = b
    ? `${b.name}: ${b.ev.feasible ? 'feasible' : 'infeasible'}, ${fmt(b.ev.flight_min)} flight min across ${b.ev.n_sorties} sorties.`
    : 'No solution.';
  draw();
  renderResults();
}

// ---------- results ----------
function renderResults() {
  const res = state.results;
  $('resultsEmpty').hidden = res.length > 0;
  $('resultsBody').hidden = res.length === 0;
  $('player').hidden = res.length === 0;
  if (!res.length) return;
  const inst = state.inst;
  const bestFeasible = Math.min(...res.filter((r) => r.ev.feasible).map((r) => r.ev.flight_min), Infinity);
  const tb = $('solverTable').querySelector('tbody');
  tb.replaceChildren();
  res.forEach((r, i) => {
    const tr = document.createElement('tr');
    tr.tabIndex = 0;
    tr.setAttribute('aria-selected', String(i === state.active));
    const best = r.ev.feasible && Math.abs(r.ev.flight_min - bestFeasible) < 1e-9;
    tr.innerHTML = `<td>${r.name}</td><td class="num">${fmt(r.ev.flight_min)}</td><td class="num">${fmt(r.ev.makespan)}</td>`
      + `<td class="num">${r.ev.n_sorties}</td><td class="num">${fmt(r.ms, 0)}</td>`
      + `<td><span class="badge ${r.ev.feasible ? 'ok' : 'bad'}">${r.ev.feasible ? 'feasible' : 'infeasible'}</span>${best ? '<span class="badge best">best</span>' : ''}</td>`;
    const pick = () => { state.active = i; draw(); renderResults(); };
    tr.addEventListener('click', pick);
    tr.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); pick(); } });
    tb.appendChild(tr);
  });
  if (!neural.ready) {
    const tr = document.createElement('tr');
    tr.className = 'disabled';
    tr.innerHTML = `<td colspan="6">Neural policy: ${neural.status}. Using greedy.</td>`;
    tb.appendChild(tr);
  }
  const cur = res[state.active];
  const v = $('violations');
  v.replaceChildren();
  for (const m of cur.ev.violations.slice(0, 5)) { const li = document.createElement('li'); li.textContent = m; v.appendChild(li); }
  if (cur.ev.violations.length > 5) { const li = document.createElement('li'); li.textContent = `…and ${cur.ev.violations.length - 5} more`; v.appendChild(li); }

  // energy per sortie vs usable battery
  const spec = inst.drone, usable = usableWh(spec);
  const en = $('energy');
  en.replaceChildren();
  for (const so of cur.ev.sorties) {
    const row = document.createElement('div');
    row.className = 'ebar';
    const pct = (so.energy_wh / spec.battery_wh) * 100;
    const over = so.energy_wh > usable + 1e-6;
    row.innerHTML = `<span>D${so.drone + 1} · sortie ${so.index + 1}</span>`
      + `<div class="etrack" title="${so.energy_wh.toFixed(1)} Wh of ${usable.toFixed(0)} Wh usable (${spec.battery_wh} Wh battery)">`
      + `<div class="reserve" style="width:${spec.reserve * 100}%"></div>`
      + `<div class="fill${over ? ' over' : ''}" style="width:${Math.min(100, pct)}%;background:${COLORS[so.drone % COLORS.length]}"></div></div>`
      + `<span class="val">${so.energy_wh.toFixed(0)} / ${usable.toFixed(0)} Wh</span>`;
    en.appendChild(row);
  }

  // timeline
  const g = $('gantt');
  g.replaceChildren();
  for (let k = 0; k < inst.n_drones; k++) {
    const row = document.createElement('div');
    row.className = 'grow';
    row.innerHTML = `<span class="lbl">D${k + 1}</span>`;
    for (const so of cur.ev.sorties.filter((s) => s.drone === k)) {
      const b = document.createElement('div');
      b.className = 'gblock';
      b.style.left = `${(so.depart / inst.horizon) * 100}%`;
      b.style.width = `${Math.max(0.5, ((so.land - so.depart) / inst.horizon) * 100)}%`;
      b.style.background = COLORS[k % COLORS.length];
      b.textContent = `S${so.index + 1}`;
      b.title = `Drone ${k + 1}, sortie ${so.index + 1}: ${so.customers.length} stops, ${so.depart.toFixed(0)}-${so.land.toFixed(0)} min`;
      row.appendChild(b);
    }
    g.appendChild(row);
  }
  const axis = document.createElement('div');
  axis.className = 'gaxis';
  for (let m = 0; m <= inst.horizon; m += 60) {
    const s = document.createElement('span');
    s.style.left = `${(m / inst.horizon) * 100}%`;
    s.textContent = m;
    axis.appendChild(s);
  }
  const wrap = document.createElement('div');
  wrap.style.position = 'relative';
  wrap.appendChild(axis);
  g.appendChild(wrap);
  const cursor = document.createElement('div');
  cursor.className = 'gcursor';
  cursor.style.left = '0';
  cursor.style.right = 'auto';
  const area = document.createElement('div');
  area.style.cssText = 'position:absolute;left:34px;right:0;top:0;bottom:0;pointer-events:none';
  area.appendChild(cursor);
  g.appendChild(area);

  // export selector
  const sel = $('sortieSel');
  const old = sel.value;
  sel.replaceChildren();
  const all = document.createElement('option');
  all.value = 'all';
  all.textContent = `All sorties (${cur.ev.sorties.length} files)`;
  sel.appendChild(all);
  cur.ev.sorties.forEach((so, i) => {
    const o = document.createElement('option');
    o.value = String(i);
    o.textContent = `Drone ${so.drone + 1}, sortie ${so.index + 1} (${so.customers.length} stops)`;
    sel.appendChild(o);
  });
  if ([...sel.options].some((o) => o.value === old)) sel.value = old;
  $('scrub').max = String(Math.ceil(cur.ev.makespan + 4));
  updateDrones();
}

function download() {
  const cur = state.results[state.active];
  if (!cur) return;
  const plans = exportPlans(state.inst, cur.routes);
  const v = $('sortieSel').value;
  let chosen = plans;
  if (v !== 'all') {
    const so = cur.ev.sorties[Number(v)];
    chosen = plans.filter((p) => p.filename === `drone${so.drone + 1}_sortie${so.index + 1}.plan`);
  }
  chosen.forEach((p, i) => setTimeout(() => {
    const blob = new Blob([JSON.stringify(p.plan, null, 2)], { type: 'application/json' });
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = p.filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(a.href), 2000);
  }, i * 250));
}

async function loadBenchmarks() {
  try {
    const r = await fetch('data/results.json', { cache: 'no-cache' });
    if (!r.ok) return;
    const d = await r.json();
    const rows = Array.isArray(d) ? d : d.rows;
    if (!rows || !rows.length) return;
    const cols = Object.keys(rows[0]);
    const t = document.createElement('table');
    t.className = 'tbl';
    t.innerHTML = `<thead><tr>${cols.map((c) => `<th scope="col">${c.replaceAll('_', ' ')}</th>`).join('')}</tr></thead>`
      + `<tbody>${rows.map((row) => `<tr>${cols.map((c) => `<td>${typeof row[c] === 'number' ? +row[c].toFixed(3) : row[c] ?? ''}</td>`).join('')}</tr>`).join('')}</tbody>`;
    $('benchTable').replaceChildren(t);
    $('bench').hidden = false;
  } catch { /* optional file */ }
}

// ---------- sandbox editing ----------
function applySandbox(mutate) {
  const prev = JSON.stringify(state.sandbox);
  mutate(state.sandbox);
  if (!refreshInstance()) {
    state.sandbox = JSON.parse(prev);
    refreshInstance();
  }
}

function randomScenario(seed = Math.floor(Math.random() * 1e6)) {
  const rnd = mulberry32(seed);
  const zones = [];
  const nz = 2 + Math.floor(rnd() * 3);
  for (let i = 0; i < nz * 6 && zones.length < nz; i++) {
    const r = 0.5 + rnd() * 0.7;
    const c = [r + 0.3 + rnd() * (AREA - 2 * r - 0.6), r + 0.3 + rnd() * (AREA - 2 * r - 0.6)];
    if (Math.hypot(c[0] - 5, c[1] - 5) < r + 1.0) continue;
    zones.push(rnd() < 0.5 ? regularPolygon(c, r, 16) : [[c[0] - r, c[1] - r * 0.7], [c[0] + r, c[1] - r * 0.7],
      [c[0] + r, c[1] + r * 0.7], [c[0] - r, c[1] + r * 0.7]]);
  }
  const customers = [];
  const kg = Number($('parcel').value);
  while (customers.length < 14) {
    const p = [0.5 + rnd() * 9, 0.5 + rnd() * 9];
    if (zones.some((z) => pointInside(p, z, 0.15)) || Math.hypot(p[0] - 5, p[1] - 5) < 0.6) continue;
    customers.push({ p: [+p[0].toFixed(2), +p[1].toFixed(2)], kg: +(Math.max(0.2, kg * (0.5 + rnd()))).toFixed(1) });
  }
  state.sandbox = { depot: [5, 5], customers, zones };
  refreshInstance();
}

function bindSandbox() {
  const svg = $('sandbox');
  let drag = null;
  svg.addEventListener('pointerdown', (e) => {
    if (state.mode !== 'sandbox') return;
    svg.setPointerCapture(e.pointerId);
    drag = { start: svgView.toKm(e), cur: svgView.toKm(e) };
  });
  svg.addEventListener('pointermove', (e) => {
    if (!drag) return;
    drag.cur = svgView.toKm(e);
    const [x0, y0] = drag.start, [x1, y1] = drag.cur;
    if (state.tool === 'rect') svgView.preview({ type: 'rect', x0: Math.min(x0, x1), y0: Math.min(y0, y1), x1: Math.max(x0, x1), y1: Math.max(y0, y1) });
    else if (state.tool === 'circle') svgView.preview({ type: 'circle', c: drag.start, r: Math.hypot(x1 - x0, y1 - y0) });
  });
  svg.addEventListener('pointerup', (e) => {
    if (!drag) return;
    const { start } = drag;
    const end = svgView.toKm(e);
    drag = null;
    svgView.preview(null);
    const dist = Math.hypot(end[0] - start[0], end[1] - start[1]);
    const tool = state.tool;
    const inFrame = (p) => p[0] >= 0 && p[0] <= AREA && p[1] >= 0 && p[1] <= AREA;
    if (tool === 'add' && dist < 0.15 && inFrame(end)) {
      if (state.sandbox.customers.length >= 80) { toast('Limit of 80 drop-offs.'); return; }
      applySandbox((s) => s.customers.push({ p: [+end[0].toFixed(2), +end[1].toFixed(2)], kg: Number($('parcel').value) }));
    } else if (tool === 'rect' && Math.abs(end[0] - start[0]) > 0.2 && Math.abs(end[1] - start[1]) > 0.2) {
      const x0 = Math.max(0, Math.min(start[0], end[0])), x1 = Math.min(AREA, Math.max(start[0], end[0]));
      const y0 = Math.max(0, Math.min(start[1], end[1])), y1 = Math.min(AREA, Math.max(start[1], end[1]));
      applySandbox((s) => s.zones.push([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]));
    } else if (tool === 'circle' && dist > 0.2) {
      applySandbox((s) => s.zones.push(regularPolygon(start, Math.min(dist, 3), 16)));
    } else if (tool === 'depot' && dist < 0.15 && inFrame(end)) {
      applySandbox((s) => { s.depot = [+end[0].toFixed(2), +end[1].toFixed(2)]; });
    } else if (tool === 'erase' && dist < 0.15) {
      applySandbox((s) => {
        const ci = s.customers.findIndex((c) => Math.hypot(c.p[0] - end[0], c.p[1] - end[1]) < 0.3);
        if (ci >= 0) { s.customers.splice(ci, 1); return; }
        const zi = s.zones.findIndex((z) => pointInside(end, z));
        if (zi >= 0) s.zones.splice(zi, 1);
      });
    }
  });
  svg.addEventListener('pointercancel', () => { drag = null; svgView.preview(null); });
}

// ---------- city mode ----------
async function loadCities() {
  let entries = [];
  try {
    const r = await fetch('data/cities/index.json', { cache: 'no-cache' });
    if (r.ok) entries = await r.json();
  } catch { /* fall back below */ }
  if (!entries.length) entries = [{ file: 'sample.json', name: 'Sample (San Diego)' }];
  state.cities = entries;
  const sel = $('citySel');
  sel.replaceChildren(...entries.map((e) => { const o = document.createElement('option'); o.value = e.file; o.textContent = e.name; return o; }));
  const want = params.get('city');
  if (want && entries.some((e) => e.file === want)) sel.value = want;
}

async function selectCity() {
  const file = $('citySel').value;
  try {
    const r = await fetch(`data/cities/${file}`);
    if (!r.ok) throw new Error(`could not load ${file}`);
    const d = await r.json();
    state.cityBase = d;
    $('drones').value = d.n_drones ?? 2;
    const w = d.wind || [0, 0];
    $('windSpeed').value = Math.round(Math.hypot(w[0], w[1]) * 60);
    const to = (Math.atan2(w[0], w[1]) * 180) / Math.PI;
    $('windDir').value = Math.round((to + 180 + 360) % 360);
    syncOutputs();
    $('cityInfo').textContent = `${d.customers.length} drop-offs, ${(d.zones || []).length} no-fly zones. Wind and fleet size can be changed.`;
    refreshInstance();
  } catch (e) { toast(String(e.message || e)); }
}

// ---------- mode and controls ----------
function syncOutputs() {
  $('parcelOut').textContent = `${Number($('parcel').value).toFixed(1)} kg`;
  $('deadlineOut').textContent = `${$('deadline').value} min`;
  $('dronesOut').textContent = $('drones').value;
  $('windSpeedOut').textContent = `${$('windSpeed').value} km/h`;
  const d = Number($('windDir').value);
  const names = ['N', 'NE', 'E', 'SE', 'S', 'SW', 'W', 'NW'];
  $('windDirOut').textContent = `${d}° ${names[Math.round(d / 45) % 8]}`;
}

async function setMode(mode) {
  state.mode = mode;
  document.querySelectorAll('.tabs [role=tab]').forEach((t) => t.setAttribute('aria-selected', String(t.dataset.mode === mode)));
  document.querySelectorAll('[data-for]').forEach((s) => { s.hidden = s.dataset.for !== mode; });
  $('map').hidden = mode !== 'city';
  $('sandbox').toggleAttribute('hidden', mode !== 'sandbox'); // SVG elements have no hidden property
  $('stage').setAttribute('aria-label', mode === 'city' ? 'City map' : 'Sandbox map');
  state.results = []; state.active = -1;
  renderResults();
  if (mode === 'city') {
    if (!mapView) {
      if (typeof L === 'undefined') { toast('Leaflet could not be loaded, so the city map is unavailable.'); return; }
      mapView = new MapView($('map'));
    }
    mapView.map.invalidateSize();
    if (!state.cityBase) await selectCity(); else refreshInstance();
    // the container has its final size only after layout; re-measure and re-fit
    await new Promise((r) => setTimeout(r, 60));
    mapView.map.invalidateSize();
    mapView.fitted = null;
    draw();
  } else {
    syncOutputs();
    refreshInstance();
  }
}

function bindControls() {
  for (const id of ['parcel', 'deadline', 'drones', 'windSpeed', 'windDir']) {
    $(id).addEventListener('input', syncOutputs);
  }
  for (const id of ['deadline', 'drones', 'windSpeed', 'windDir']) $(id).addEventListener('change', () => refreshInstance());
  document.querySelectorAll('.tabs [role=tab]').forEach((t) => t.addEventListener('click', () => setMode(t.dataset.mode)));
  document.querySelectorAll('.tool').forEach((b) => b.addEventListener('click', () => {
    state.tool = b.dataset.tool;
    document.querySelectorAll('.tool').forEach((x) => x.setAttribute('aria-pressed', String(x === b)));
  }));
  $('solveBtn').addEventListener('click', solve);
  $('randomBtn').addEventListener('click', () => randomScenario());
  $('clearBtn').addEventListener('click', () => applySandbox((s) => { s.customers = []; s.zones = []; }));
  $('citySel').addEventListener('change', selectCity);
  $('downloadBtn').addEventListener('click', download);
  $('playBtn').addEventListener('click', () => {
    state.playing = !state.playing;
    $('playBtn').textContent = state.playing ? 'Pause' : 'Play';
  });
  $('scrub').addEventListener('input', () => { state.t = Number($('scrub').value); updateDrones(); });
}

// ---------- start ----------
async function main() {
  svgView = new SvgView($('sandbox'));
  bindControls();
  bindSandbox();
  window.addEventListener('resize', () => mapView?.map.invalidateSize());
  syncOutputs();
  loadBenchmarks();
  const loading = neural.tryLoad(params.get('model') || 'model/').then(() => {
    $('modelStatus').textContent = neural.ready ? neural.status : 'Neural policy: neural model not loaded yet (using greedy).';
    if (state.results.length) renderResults();
  });
  await loadCities();
  const mode = params.get('mode') === 'city' ? 'city' : 'sandbox';
  if (mode === 'sandbox') {
    $('windSpeed').value = 14; $('windDir').value = 250; $('drones').value = 2;
    syncOutputs();
    randomScenario(Number(params.get('seed') ?? 11));
  }
  await setMode(mode);
  if (params.get('autosolve')) { await loading; await solve(); }
  document.body.dataset.ready = '1';
}
main().catch((e) => { toast(String(e && e.message || e)); document.body.dataset.error = String(e && e.stack || e); });
window.addEventListener('error', (e) => { document.body.dataset.error = String(e.message); });
