// Pluggable neural policy run with onnxruntime-web. The files and tensor names come from
// model/contract.json so a retrained export only needs a new contract. See docs/model/README.md.
import { routing } from './instance.js';
import { construct } from './solvers.js';
import { energyWh, simulateSortie, usableWh } from './sim.js';

const ORT_URL = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/ort.min.js';

export function loadScript(src) {
  return new Promise((resolve, reject) => {
    const s = document.createElement('script');
    s.src = src;
    s.onload = resolve;
    s.onerror = () => reject(new Error(`could not load ${src}`));
    document.head.appendChild(s);
  });
}

const tensorOf = (ort, dtype, data, dims) => {
  const Ctor = { float32: Float32Array, int64: BigInt64Array, bool: Uint8Array, int32: Int32Array }[dtype];
  if (!Ctor) throw new Error(`unsupported tensor dtype ${dtype}`);
  const arr = Ctor === BigInt64Array ? BigInt64Array.from(data, (x) => BigInt(x)) : Ctor.from(data);
  return new ort.Tensor(dtype, arr, dims);
};

/** Feature name -> value for every node; names come from the contract. */
function nodeFeature(inst, name, i, sc) {
  const tm = routing(inst).time;
  const depot = i === 0;
  switch (name) {
    case 'is_depot': return depot ? 1 : 0;
    case 'x': return (depot ? inst.depot : inst.customers[i - 1])[0] / sc.area_km;
    case 'y': return (depot ? inst.depot : inst.customers[i - 1])[1] / sc.area_km;
    case 'demand': return depot ? 0 : inst.demand[i - 1] / inst.drone.max_payload;
    case 'tw_start': return depot ? 0 : inst.tw[i - 1][0] / inst.horizon;
    case 'tw_end': return depot ? 1 : inst.tw[i - 1][1] / inst.horizon;
    case 'time_from_depot': return tm[0][i] / inst.horizon;
    case 'time_to_depot': return tm[i][0] / inst.horizon;
    case 'service': return depot ? 0 : inst.drone.service_min / inst.horizon;
    default: return 0;
  }
}

function globalFeature(inst, name) {
  const a = inst.drone.airspeed;
  switch (name) {
    case 'wind_x': return inst.wind[0] / a;
    case 'wind_y': return inst.wind[1] / a;
    case 'n_drones': return inst.n_drones / 10;
    case 'usable_wh': return usableWh(inst.drone) / inst.drone.battery_wh;
    case 'max_payload': return inst.drone.max_payload / 2.5;
    case 'horizon': return inst.horizon / 240;
    case 'n_customers': return inst.n / 100;
    default: return 0;
  }
}

function contextFeature(inst, name, st) {
  const tm = routing(inst).time;
  switch (name) {
    case 'payload_left': return st.payloadLeft / inst.drone.max_payload;
    case 'energy_left': return Math.max(0, 1 - st.energyUsed / usableWh(inst.drone));
    case 'time_now': return st.t / inst.horizon;
    case 'cur_x': return (st.pos === 0 ? inst.depot : inst.customers[st.pos - 1])[0] / 10;
    case 'cur_y': return (st.pos === 0 ? inst.depot : inst.customers[st.pos - 1])[1] / 10;
    case 'time_home': return tm[st.pos][0] / inst.horizon;
    case 'is_start': return st.pos === 0 ? 1 : 0;
    default: return 0;
  }
}

/** State of a partly built sortie (same bookkeeping as simulateSortie). */
function partialState(inst, sortie, ready) {
  const r = sortie.length ? simulateSortie(inst, sortie, ready) : null;
  if (!r) return { payloadLeft: 0, energyUsed: 0, t: ready, pos: 0 };
  const tm = routing(inst).time;
  const last = r.stops[r.stops.length - 1];
  // energy up to and including the last service, i.e. without the flight home
  const home = tm[last.node][0];
  const energyUsed = r.energy_wh - energyWh(inst.drone, 0, home);
  return { payloadLeft: 0, energyUsed, t: last.leave, pos: last.node };
}

export class NeuralPolicy {
  constructor() {
    this.ready = false;
    this.status = 'neural model not loaded yet';
    this.contract = null;
  }

  /**
   * Try to load model/contract.json plus the encoder and decoder files it names.
   * `ortLib` can be injected (tests); otherwise onnxruntime-web is loaded from a CDN.
   */
  async tryLoad(baseUrl = 'model/', ortLib = null) {
    try {
      const resp = await fetch(`${baseUrl}contract.json`, { cache: 'no-cache' });
      if (!resp.ok) throw new Error('no contract');
      const contract = await resp.json();
      if (!contract?.encoder?.file || !contract?.decoder?.file) throw new Error('contract incomplete');
      if (!ortLib) {
        if (!globalThis.ort) await loadScript(ORT_URL);
        ortLib = globalThis.ort;
      }
      this.ort = ortLib;
      this.contract = contract;
      this.encoder = await ortLib.InferenceSession.create(`${baseUrl}${contract.encoder.file}`);
      this.decoder = await ortLib.InferenceSession.create(`${baseUrl}${contract.decoder.file}`);
      this.ready = true;
      this.status = `neural model loaded (${contract.name || 'unnamed'})`;
    } catch (e) {
      this.ready = false;
      this.status = 'neural model not loaded yet';
      this.error = String(e);
    }
    return this.ready;
  }

  shapeOf(section, name) {
    return this.contract[section].inputs?.[name] ?? {};
  }

  async encode(inst) {
    const { ort, contract } = this;
    const n = inst.n + 1;
    const tm = routing(inst).time;
    const sc = { area_km: contract.scales?.area_km ?? 10 };
    const feats = contract.features?.node ?? ['is_depot', 'x', 'y', 'demand', 'tw_start', 'tw_end'];
    const glob = contract.features?.globals ?? ['wind_x', 'wind_y', 'n_drones', 'usable_wh'];
    const nodeData = [];
    for (let i = 0; i < n; i++) for (const f of feats) nodeData.push(nodeFeature(inst, f, i, sc));
    const timeData = [];
    const tScale = contract.scales?.time ?? inst.horizon;
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) timeData.push(tm[i][j] / tScale);
    const globData = glob.map((g) => globalFeature(inst, g));
    const available = {
      node_feats: tensorOf(ort, 'float32', nodeData, [1, n, feats.length]),
      time: tensorOf(ort, 'float32', timeData, [1, n, n]),
      globals: tensorOf(ort, 'float32', globData, [1, glob.length]),
    };
    const feeds = {};
    for (const name of this.encoder.inputNames) {
      if (!(name in available)) throw new Error(`encoder input "${name}" is not provided by the demo`);
      feeds[name] = available[name];
    }
    return this.encoder.run(feeds);
  }

  /** Greedy decoding with feasibility masking. Returns routes like the other solvers. */
  async solve(inst) {
    if (!this.ready) throw new Error(this.status);
    const { ort, contract } = this;
    const enc = await this.encode(inst);
    const n = inst.n + 1;
    const ctxNames = contract.features?.context ?? ['payload_left', 'energy_left', 'time_now'];
    const maskType = contract.decoder.mask_dtype ?? 'bool';
    const logpName = contract.decoder.output ?? this.decoder.outputNames[0];
    const chooser = async ({ sortie, feasible, ready }) => {
      const st = partialState(inst, sortie, ready);
      st.payloadLeft = sortie.length ? inst.drone.max_payload - sortie.reduce((s, c) => s + inst.demand[c - 1], 0) : inst.drone.max_payload;
      const allowed = new Array(n).fill(0);
      for (const c of feasible) allowed[c] = 1;
      if (sortie.length) allowed[0] = 1; // may return to the depot to close the sortie
      const available = {
        context: tensorOf(ort, 'float32', ctxNames.map((c) => contextFeature(inst, c, st)), [1, ctxNames.length]),
        mask: tensorOf(ort, maskType, allowed, [1, n]),
        cur_idx: tensorOf(ort, 'int64', [st.pos], [1]),
      };
      const feeds = {};
      for (const name of this.decoder.inputNames) {
        feeds[name] = name in available ? available[name] : enc[name];
        if (!feeds[name]) throw new Error(`decoder input "${name}" has no source`);
      }
      const out = await this.decoder.run(feeds);
      const logp = out[logpName].data;
      let best = -1;
      for (let i = 0; i < n; i++) if (allowed[i] && (best < 0 || logp[i] > logp[best])) best = i;
      return best;
    };
    return construct(inst, chooser);
  }
}
