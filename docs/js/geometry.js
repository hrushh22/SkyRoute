// Planar geometry, visibility graph and fastest paths. Port of skyroute/geometry.py and the
// routing part of skyroute/instance.py. Units: km, minutes. Points are [x, y].

export const EPS = 1e-7;

export function signedArea(poly) {
  let s = 0;
  for (let i = 0; i < poly.length; i++) {
    const [x1, y1] = poly[i];
    const [x2, y2] = poly[(i + 1) % poly.length];
    s += x1 * y2 - x2 * y1;
  }
  return 0.5 * s;
}

export function ensureCcw(poly) {
  const p = poly.map((q) => [q[0], q[1]]);
  return signedArea(p) < 0 ? p.reverse() : p;
}

export function isConvex(poly) {
  if (poly.length < 3 || signedArea(poly) <= 0) return false;
  const n = poly.length;
  for (let i = 0; i < n; i++) {
    const a = poly[i], b = poly[(i + 1) % n], c = poly[(i + 2) % n];
    const cross = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]);
    if (!(cross > 0)) return false;
  }
  return true;
}

/** CCW k-gon that circumscribes the circle of the given radius. */
export function regularPolygon(center, radius, k = 12, rotation = 0) {
  const r = radius / Math.cos(Math.PI / k);
  const out = [];
  for (let i = 0; i < k; i++) {
    const a = rotation + (2 * Math.PI * i) / k;
    out.push([center[0] + r * Math.cos(a), center[1] + r * Math.sin(a)]);
  }
  return out;
}

export function rectangle(center, width, height, rotation = 0) {
  const hw = width / 2, hh = height / 2;
  const c = Math.cos(rotation), s = Math.sin(rotation);
  return [[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]].map(([x, y]) => [
    center[0] + x * c - y * s,
    center[1] + x * s + y * c,
  ]);
}

/** Scale a convex polygon about its vertex centroid so its outline lies outside the original. */
export function inflate(poly, rel = 1e-4) {
  let cx = 0, cy = 0;
  for (const p of poly) { cx += p[0]; cy += p[1]; }
  cx /= poly.length; cy /= poly.length;
  return poly.map((p) => [cx + (p[0] - cx) * (1 + rel), cy + (p[1] - cy) * (1 + rel)]);
}

function edgeNormals(poly) {
  const n = poly.length;
  const out = new Array(n);
  for (let k = 0; k < n; k++) {
    const a = poly[k], b = poly[(k + 1) % n];
    const ex = b[0] - a[0], ey = b[1] - a[1];
    const len = Math.hypot(ex, ey);
    out[k] = [ey / len, -ex / len]; // outward for CCW
  }
  return out;
}

const normalCache = new WeakMap();
function normalsOf(poly) {
  let v = normalCache.get(poly);
  if (!v) { v = edgeNormals(poly); normalCache.set(poly, v); }
  return v;
}

/** True when the point lies in the interior of the polygon grown by `margin` km. */
export function pointInside(p, poly, margin = 0) {
  const nrm = normalsOf(poly);
  for (let k = 0; k < poly.length; k++) {
    const d = (p[0] - poly[k][0]) * nrm[k][0] + (p[1] - poly[k][1]) * nrm[k][1];
    if (!(d < margin - EPS)) return false;
  }
  return true;
}

/** Cyrus-Beck: true when segment a->b passes through the interior of a convex polygon. */
export function segmentBlocked(a, b, polys) {
  const dx = b[0] - a[0], dy = b[1] - a[1];
  const segLen = Math.hypot(dx, dy);
  for (const poly of polys) {
    const nrm = normalsOf(poly);
    let tEnter = 0, tLeave = 1, outside = false;
    for (let k = 0; k < poly.length; k++) {
      const num = (a[0] - poly[k][0]) * nrm[k][0] + (a[1] - poly[k][1]) * nrm[k][1];
      const den = dx * nrm[k][0] + dy * nrm[k][1];
      if (Math.abs(den) < 1e-15) {
        if (num > -EPS) outside = true;
        continue;
      }
      const t = -num / den;
      if (den < 0) { if (t > tEnter) tEnter = t; } else if (t < tLeave) tLeave = t;
    }
    if (!outside && (tLeave - tEnter) * segLen > EPS) return true;
  }
  return false;
}

/** Ground speed along unit direction (ux, uy) with steady wind [wx, wy] and airspeed. */
export function groundSpeed(ux, uy, wind, airspeed) {
  const along = ux * wind[0] + uy * wind[1];
  const cross = ux * wind[1] - uy * wind[0];
  return along + Math.sqrt(airspeed * airspeed - cross * cross);
}

function dijkstraDense(W, v, src) {
  const dist = new Float64Array(v).fill(Infinity);
  const pred = new Int32Array(v).fill(-1);
  const done = new Uint8Array(v);
  dist[src] = 0;
  for (let it = 0; it < v; it++) {
    let u = -1, best = Infinity;
    for (let i = 0; i < v; i++) if (!done[i] && dist[i] < best) { best = dist[i]; u = i; }
    if (u < 0) break;
    done[u] = 1;
    const row = u * v;
    for (let w = 0; w < v; w++) {
      const c = W[row + w];
      if (c === Infinity || done[w]) continue;
      const nd = best + c;
      if (nd < dist[w]) { dist[w] = nd; pred[w] = u; }
    }
  }
  return { dist, pred };
}

/**
 * Visibility graph over the points and the (inflated) zone corners with directed wind edge
 * times, solved with Dijkstra from every point. Returns
 * { time, dist, nodes, pred } with time/dist as m x m arrays and pred as m Int32Arrays.
 */
export function computeRouting(points, zones, wind, airspeed) {
  const m = points.length;
  if (Math.hypot(wind[0], wind[1]) >= airspeed) throw new Error('wind speed must be below the airspeed');
  const corners = [];
  for (const z of zones) for (const c of inflate(z)) corners.push(c);
  const extra = corners.filter((c) => !zones.some((z) => pointInside(c, z)));
  const nodes = points.concat(extra);
  const v = nodes.length;
  const T = new Float64Array(v * v).fill(Infinity);
  const L = new Float64Array(v * v).fill(Infinity);
  for (let i = 0; i < v; i++) {
    for (let j = i + 1; j < v; j++) {
      const len = Math.hypot(nodes[j][0] - nodes[i][0], nodes[j][1] - nodes[i][1]);
      if (!(len > 1e-9) || segmentBlocked(nodes[i], nodes[j], zones)) continue;
      const ux = (nodes[j][0] - nodes[i][0]) / len, uy = (nodes[j][1] - nodes[i][1]) / len;
      T[i * v + j] = len / groundSpeed(ux, uy, wind, airspeed);
      T[j * v + i] = len / groundSpeed(-ux, -uy, wind, airspeed);
      L[i * v + j] = L[j * v + i] = len;
    }
  }
  const time = [], dist = [], pred = [];
  for (let i = 0; i < m; i++) {
    const a = dijkstraDense(T, v, i);
    const b = dijkstraDense(L, v, i);
    time.push(Array.from(a.dist.subarray(0, m)));
    dist.push(Array.from(b.dist.subarray(0, m)));
    pred.push(a.pred);
    if (time[i].some((x) => !Number.isFinite(x))) {
      throw new Error('some nodes cannot reach each other around the no-fly zones');
    }
  }
  return { time, dist, nodes, pred };
}

/** Waypoints of the fastest path from node i to node j (both ends included). */
export function pathBetween(routing, i, j) {
  const nodes = [j];
  while (nodes[nodes.length - 1] !== i) {
    const p = routing.pred[i][nodes[nodes.length - 1]];
    if (p < 0) throw new Error(`no path from ${i} to ${j}`);
    nodes.push(p);
  }
  return nodes.reverse().map((k) => routing.nodes[k]);
}
