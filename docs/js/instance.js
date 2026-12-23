// Problem instance: same JSON format as Instance.to_dict() in skyroute/instance.py.
import { computeRouting, ensureCcw, isConvex, pathBetween, pointInside } from './geometry.js';

export const DEFAULT_DRONE = {
  airspeed: 1.0, empty_mass: 2.0, max_payload: 2.5, battery_wh: 300.0, reserve: 0.2,
  power_coef: 70.7, service_min: 1.0, swap_min: 5.0,
};

export function makeInstance(d) {
  const inst = {
    name: d.name || '',
    depot: [d.depot[0], d.depot[1]],
    customers: d.customers.map((p) => [p[0], p[1]]),
    demand: Array.from(d.demand),
    tw: d.tw.map((t) => [t[0], t[1]]),
    zones: (d.zones || []).map(ensureCcw),
    wind: [d.wind?.[0] ?? 0, d.wind?.[1] ?? 0],
    n_drones: d.n_drones ?? 2,
    horizon: d.horizon ?? 240,
    drone: { ...DEFAULT_DRONE, ...(d.drone || {}) },
    origin: d.origin ? [d.origin[0], d.origin[1]] : null,
    _routing: null,
  };
  const n = inst.customers.length;
  if (inst.demand.length !== n || inst.tw.length !== n) throw new Error('customers, demand and tw must match');
  if (inst.demand.some((q) => q <= 0 || q > inst.drone.max_payload)) {
    throw new Error('each demand must be in (0, max_payload]');
  }
  for (const z of inst.zones) {
    if (!isConvex(z)) throw new Error('no-fly zones must be convex polygons');
    if ([inst.depot, ...inst.customers].some((p) => pointInside(p, z))) {
      throw new Error('depot or a customer lies inside a no-fly zone');
    }
  }
  Object.defineProperty(inst, 'n', { value: n, enumerable: false });
  return inst;
}

export function points(inst) {
  return [inst.depot, ...inst.customers];
}

export function routing(inst) {
  if (!inst._routing) inst._routing = computeRouting(points(inst), inst.zones, inst.wind, inst.drone.airspeed);
  return inst._routing;
}

export function path(inst, i, j) {
  return pathBetween(routing(inst), i, j);
}

export function toDict(inst) {
  const { _routing, ...rest } = inst;
  return rest;
}
