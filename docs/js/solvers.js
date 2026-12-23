// Constructive solver skeleton, nearest-feasible greedy, and a feasibility-keeping local search.
import { routing } from './instance.js';
import { evaluate, fromSorties, simulateSortie } from './sim.js';

const feasibleAppend = (inst, sortie, c, ready) =>
  simulateSortie(inst, [...sortie, c], ready).violations.length === 0;

/**
 * Build routes by repeatedly extending a sortie on the earliest-ready drone.
 * `choose({ inst, sortie, feasible, ready, unserved })` returns a customer id from `feasible`,
 * or 0 to close the sortie (only allowed when the sortie is not empty). It may be async.
 */
export async function construct(inst, choose) {
  const unserved = new Set(Array.from({ length: inst.n }, (_, i) => i + 1));
  const ready = new Array(inst.n_drones).fill(0);
  const routes = Array.from({ length: inst.n_drones }, () => []);
  const sequence = []; // sorties in creation order, which fromSorties replays exactly
  while (unserved.size) {
    let k = 0;
    for (let i = 1; i < ready.length; i++) if (ready[i] < ready[k]) k = i;
    const sortie = [];
    for (;;) {
      const feasible = [...unserved].filter((c) => feasibleAppend(inst, sortie, c, ready[k]));
      if (!feasible.length) break;
      let pick = await choose({ inst, sortie, feasible, ready: ready[k], unserved });
      if (pick === 0 && sortie.length) break;
      if (!feasible.includes(pick)) pick = feasible[0];
      sortie.push(pick);
      unserved.delete(pick);
    }
    if (!sortie.length) {
      // Nothing fits alone any more: keep the most urgent customer so the result is reported
      // as infeasible rather than silently dropped.
      let best = null;
      for (const c of unserved) if (best === null || inst.tw[c - 1][1] < inst.tw[best - 1][1]) best = c;
      sortie.push(best);
      unserved.delete(best);
    }
    routes[k].push(sortie);
    sequence.push(sortie);
    ready[k] = simulateSortie(inst, sortie, ready[k]).land + inst.drone.swap_min;
  }
  Object.defineProperty(routes, 'sequence', { value: sequence, enumerable: false });
  return routes;
}

/** Nearest feasible customer by flight time; the first stop of a sortie is the most urgent. */
export function greedyChooser({ inst, sortie, feasible }) {
  const tm = routing(inst).time;
  if (!sortie.length) {
    return feasible.reduce((a, c) => (inst.tw[c - 1][1] < inst.tw[a - 1][1] ? c : a));
  }
  const pos = sortie[sortie.length - 1];
  return feasible.reduce((a, c) => (tm[pos][c] < tm[pos][a] ? c : a));
}

export const greedy = (inst) => construct(inst, greedyChooser);

const score = (inst, sorties) => {
  const ev = evaluate(inst, fromSorties(inst, sorties));
  return [ev.violations.length, ev.flight_min];
};
const better = (a, b) => a[0] < b[0] || (a[0] === b[0] && a[1] < b[1] - 1e-9);

/**
 * 2-opt (segment reversal) and relocate moves, first improvement. A move is accepted only when
 * it does not add violations and lowers total flight time, so a feasible start stays feasible.
 */
export function localSearch(inst, routes, { budgetMs = 1500, onProgress } = {}) {
  let sorties = (routes.sequence ?? routes.flat()).map((s) => [...s]);
  let cur = score(inst, sorties);
  const t0 = performance.now();
  let improved = true;
  const tryAccept = (cand) => {
    const cleaned = cand.filter((s) => s.length);
    const sc = score(inst, cleaned);
    if (better(sc, cur)) { sorties = cleaned; cur = sc; return true; }
    return false;
  };
  const timeUp = () => performance.now() - t0 > budgetMs;
  while (improved && !timeUp()) {
    improved = false;
    // 2-opt inside each sortie
    for (let a = 0; a < sorties.length && !timeUp(); a++) {
      for (let i = 0; i < sorties[a].length - 1; i++) {
        for (let j = i + 1; j < sorties[a].length; j++) {
          const cand = sorties.map((s) => [...s]);
          cand[a] = [...cand[a].slice(0, i), ...cand[a].slice(i, j + 1).reverse(), ...cand[a].slice(j + 1)];
          if (tryAccept(cand)) improved = true;
        }
      }
    }
    // relocate one customer to any position of any sortie
    for (let a = 0; a < sorties.length && !timeUp(); a++) {
      for (let i = 0; i < sorties[a].length; i++) {
        for (let b = 0; b < sorties.length; b++) {
          const lenB = sorties[b].length - (a === b ? 1 : 0);
          for (let p = 0; p <= lenB; p++) {
            if (a === b && (p === i || p === i + 1)) continue;
            const cand = sorties.map((s) => [...s]);
            const [c] = cand[a].splice(i, 1);
            cand[b].splice(a === b && p > i ? p - 1 : p, 0, c);
            if (tryAccept(cand)) { improved = true; break; }
          }
          if (improved) break;
        }
        if (improved) break;
      }
      if (improved) break;
    }
    onProgress?.(cur);
  }
  return fromSorties(inst, sorties);
}
