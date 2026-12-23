// Neural policy run with onnxruntime-web. Follows model/contract.json written by
// skyroute/rl/export_onnx.py: encoder.onnx (node, edge, glob) and decoder_step.onnx, with the
// environment loop (context, feasibility mask, depot action 0 = close sortie) run here by
// neuralenv.js. POMO multi-start greedy decoding, optional x8 symmetry augmentation.
import { RolloutEnv, buildFeatures } from './neuralenv.js';
import { fromSorties } from './sim.js';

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

export class NeuralPolicy {
  constructor() {
    this.ready = false;
    this.status = 'neural model not loaded yet';
    this.contract = null;
  }

  /**
   * Load `${baseUrl}contract.json` and the encoder and decoder files it names.
   * `ortLib` can be injected (tests); otherwise onnxruntime-web is loaded from a CDN.
   */
  async tryLoad(baseUrl = 'model/', ortLib = null) {
    try {
      const resp = await fetch(`${baseUrl}contract.json`, { cache: 'no-cache' });
      if (!resp.ok) throw new Error('no contract');
      const contract = await resp.json();
      if (!contract?.encoder?.file || !contract?.decoder_step?.file) throw new Error('contract incomplete');
      if (!ortLib) {
        if (!globalThis.ort) await loadScript(ORT_URL);
        ortLib = globalThis.ort;
        if (ortLib.env?.wasm) ortLib.env.wasm.numThreads = 1;
      }
      this.ort = ortLib;
      this.contract = contract;
      this.encoder = await ortLib.InferenceSession.create(`${baseUrl}${contract.encoder.file}`);
      this.decoder = await ortLib.InferenceSession.create(`${baseUrl}${contract.decoder_step.file}`);
      this.ready = true;
      this.status = `neural model loaded (${contract.format || 'skyroute policy'})`;
    } catch (e) {
      this.ready = false;
      this.status = 'neural model not loaded yet';
      this.error = String(e);
    }
    return this.ready;
  }

  /**
   * Greedy POMO decoding. Returns { routes, best, rollouts, trace } where `trace` holds the
   * first `record` steps of rollout 0 (log-probs, context, mask) for parity tests.
   */
  async decode(inst, { pomo = 32, augment = false, record = 0 } = {}) {
    if (!this.ready) throw new Error(this.status);
    const { ort, contract } = this;
    const syms = contract.features?.augmentation?.symmetries ?? [[[1, 0], [0, 1]]];
    const sym = augment ? syms : null;
    const A = augment ? syms.length : 1;
    const P = Math.min(pomo, inst.n);
    const N = inst.n + 1;
    const f = buildFeatures(inst, sym);
    const encOut = await this.encoder.run({
      node: new ort.Tensor('float32', f.node, [A, N, 10]),
      edge: new ort.Tensor('float32', f.edge, [A, N, N, 2]),
      glob: new ort.Tensor('float32', f.glob, [A, 4]),
    });
    const envs = Array.from({ length: A }, () => new RolloutEnv(inst, P));
    for (const env of envs) for (let p = 0; p < P; p++) env.step(p, env.pomoStart(p));
    const trace = [];
    for (let step = 0; envs.some((e) => !e.allDone); step++) {
      const cur = new BigInt64Array(A * P), ctx = new Float32Array(A * P * 7), mask = new Uint8Array(A * P * N);
      envs.forEach((env, a) => {
        for (let p = 0; p < P; p++) {
          const s = env.r[p], o = a * P + p;
          cur[o] = BigInt(s.cur);
          ctx.set(env.context(p), o * 7);
          mask.set(s.mask, o * N);
        }
      });
      const feeds = {
        emb: encOut.emb, glimpse_k: encOut.glimpse_k, glimpse_v: encOut.glimpse_v,
        logit_k: encOut.logit_k, graph_mean: encOut.graph_mean,
        cur: new ort.Tensor('int64', cur, [A, P]),
        ctx: new ort.Tensor('float32', ctx, [A, P, 7]),
        mask: new ort.Tensor('bool', mask, [A, P, N]),
      };
      const logp = (await this.decoder.run(feeds)).logp.data;
      if (step < record) {
        trace.push({ logp: Array.from(logp.subarray(0, N)), ctx: Array.from(ctx.subarray(0, 7)),
          mask: Array.from(mask.subarray(0, N)), cur: Number(cur[0]) });
      }
      envs.forEach((env, a) => {
        for (let p = 0; p < P; p++) {
          if (env.r[p].done) continue;
          const row = (a * P + p) * N;
          let best = 0;
          for (let j = 1; j < N; j++) if (logp[row + j] > logp[row + best]) best = j;
          env.step(p, best);
        }
      });
    }
    let best = null;
    envs.forEach((env, a) => {
      for (let p = 0; p < P; p++) {
        const r = env.reward(p);
        if (!best || r > best.reward) best = { a, p, reward: r, env };
      }
    });
    const rollouts = envs.map((env) => Array.from({ length: P }, (_, p) => ({
      actions: env.r[p].actions, reward: env.reward(p), sorties: env.sorties(p), failed: env.r[p].failed,
    })));
    return { best, rollouts, trace, sorties: best.env.sorties(best.p), failed: best.env.r[best.p].failed };
  }

  /** Routes in the same shape as the other solvers (unserved customers become solo sorties). */
  async solve(inst, opts = {}) {
    const out = await this.decode(inst, opts);
    const sorties = out.sorties.map((s) => [...s]);
    const served = new Set(sorties.flat());
    for (let c = 1; c <= inst.n; c++) if (!served.has(c)) sorties.push([c]);
    return fromSorties(inst, sorties);
  }
}
