// QGroundControl .plan export. Port of skyroute/export_qgc.py.
import { path } from './instance.js';

export const EARTH_RADIUS_KM = 6371.0088;
export const DEFAULT_ORIGIN = [32.7157, -117.1611];
const CMD = { WAYPOINT: 16, LOITER_TIME: 19, RTL: 20, TAKEOFF: 22, GRIPPER: 211 };
const rad = (d) => (d * Math.PI) / 180;
const deg = (r) => (r * 180) / Math.PI;

export function localToLatLon(p, origin) {
  const [lat0, lon0] = origin;
  return [
    lat0 + deg(p[1] / EARTH_RADIUS_KM),
    lon0 + deg(p[0] / (EARTH_RADIUS_KM * Math.cos(rad(lat0)))),
  ];
}

export function latLonToLocal(ll, origin) {
  const [lat0, lon0] = origin;
  return [
    rad(ll[1] - lon0) * EARTH_RADIUS_KM * Math.cos(rad(lat0)),
    rad(ll[0] - lat0) * EARTH_RADIUS_KM,
  ];
}

export function sortiePlan(inst, sortie, altitudeM = 60, cruiseSpeedMs = null) {
  const origin = inst.origin || DEFAULT_ORIGIN;
  const cruise = cruiseSpeedMs ?? (inst.drone.airspeed * 1000) / 60;
  const hold = inst.drone.service_min * 60;
  const ll = (p) => localToLatLon(p, origin);
  const items = [];
  const add = (command, params) => items.push({
    AMSLAltAboveTerrain: null, Altitude: params[6] ?? 0, AltitudeMode: 1, autoContinue: true,
    command, doJumpId: items.length + 1, frame: 3, params, type: 'SimpleItem',
  });
  const home = ll(inst.depot);
  add(CMD.TAKEOFF, [0, 0, 0, null, home[0], home[1], altitudeM]);
  const stops = [0, ...sortie, 0];
  for (let s = 0; s + 1 < stops.length; s++) {
    const a = stops[s], b = stops[s + 1];
    for (const p of path(inst, a, b).slice(1)) {
      const [lat, lon] = ll(p);
      add(CMD.WAYPOINT, [0, 0, 0, null, lat, lon, altitudeM]);
    }
    if (b !== 0) {
      const [lat, lon] = ll(inst.customers[b - 1]);
      add(CMD.LOITER_TIME, [hold, 0, 0, 1, lat, lon, altitudeM]);
      add(CMD.GRIPPER, [1, 0, 0, 0, 0, 0, 0]);
    }
  }
  add(CMD.RTL, [0, 0, 0, 0, 0, 0, 0]);
  let notes = 'Simplified energy and wind model; not flight-tested.';
  if (!inst.origin) {
    notes += ` Instance has no geographic origin: local frame placed at the default origin ${DEFAULT_ORIGIN[0]}, ${DEFAULT_ORIGIN[1]}.`;
  }
  return {
    fileType: 'Plan',
    geoFence: {
      circles: [],
      polygons: inst.zones.map((z) => ({ inclusion: false, polygon: z.map(ll), version: 1 })),
      version: 2,
    },
    groundStation: 'QGroundControl',
    mission: {
      cruiseSpeed: cruise, firmwareType: 12, hoverSpeed: 5, items,
      plannedHomePosition: [home[0], home[1], 0], vehicleType: 2, version: 2,
    },
    rallyPoints: { points: [], version: 2 },
    version: 1,
    notes,
  };
}

/** [{ filename, plan }] one entry per sortie, named like the Python exporter. */
export function exportPlans(inst, routes, opts = {}) {
  const out = [];
  routes.forEach((drone, k) => drone.forEach((sortie, s) => {
    out.push({
      filename: `drone${k + 1}_sortie${s + 1}.plan`,
      plan: sortiePlan(inst, sortie, opts.altitudeM ?? 60, opts.cruiseSpeedMs ?? null),
    });
  }));
  return out;
}
