"""Batched routing environment in torch that reproduces `skyroute.evaluate` exactly.

A batch holds B instances with the same number of customers; each instance runs P rollouts in
parallel (POMO). A rollout builds sorties one stop at a time:

* action 0 closes the open sortie (fly home), action j >= 1 visits customer j;
* a new sortie goes to the drone that is ready first (ties: lowest index), exactly like
  `Solution.from_sorties`, and departs just in time for its first customer;
* the mask only allows actions that keep the whole solution feasible under `evaluate`'s rules
  (payload, time window end, payload-dependent sortie energy, horizon);
* a rollout with an empty sortie and no customer it can still serve is FAILED: it stops and
  its reward carries a penalty per unserved customer.

Payload-dependent energy: the payload of a sortie is the sum of its demands, so adding customer
j raises the mass on every earlier segment of the open sortie. The env keeps, per rollout, the
mass and duration of each segment (flight + hover wait + service) of the open sortie, so the
exact sortie energy with j appended is

    sum_s P(m_s + d_j) tau_s + P(d_j) (T[cur, j] + wait_j + service) + P(0) T[j, 0],

with P(m) = c (m_empty + m)^1.5 / 60 in Wh per minute. All state is float64 by default so the
totals match `evaluate` to well below 1e-6.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from ..energy import DroneSpec
from ..instance import Instance
from ..solution import TOL, Solution

DEPOT = 0
N_CONTEXT = 7  # scalars in the decoder context vector, see `DroneEnv.context`


@dataclass
class Batch:
    """B instances with the same number of customers n (N = n + 1 nodes, node 0 = depot)."""

    time: torch.Tensor  # (B, N, N) directed fastest flight minutes
    demand: torch.Tensor  # (B, N) kg, depot 0
    tw: torch.Tensor  # (B, N, 2) earliest / latest service start, depot (0, horizon)
    coords: torch.Tensor  # (B, N, 2) km
    wind: torch.Tensor  # (B, 2) km/min
    n_drones: torch.Tensor  # (B,) long
    horizon: torch.Tensor  # (B,)
    drone: DroneSpec  # shared by the whole batch

    @property
    def size(self) -> int:
        return self.time.shape[0]

    @property
    def n_nodes(self) -> int:
        return self.time.shape[1]

    @property
    def device(self) -> torch.device:
        return self.time.device

    def _map(self, fn_float, fn_long) -> Batch:
        return Batch(
            time=fn_float(self.time), demand=fn_float(self.demand), tw=fn_float(self.tw),
            coords=fn_float(self.coords), wind=fn_float(self.wind),
            n_drones=fn_long(self.n_drones), horizon=fn_float(self.horizon), drone=self.drone,
        )

    def to(self, device=None, dtype=None) -> Batch:
        return self._map(lambda t: t.to(device=device, dtype=dtype or t.dtype),
                         lambda t: t.to(device=device))

    def index(self, idx) -> Batch:
        return self._map(lambda t: t[idx], lambda t: t[idx])

    def repeat(self, r: int) -> Batch:
        """Stack r copies: copy a of instance b sits at row a * B + b."""
        def rep(t):
            return t.repeat(r, *([1] * (t.dim() - 1)))
        return self._map(rep, rep)

    @classmethod
    def from_instances(cls, insts: list[Instance], dtype=torch.float64, device="cpu") -> Batch:
        n = insts[0].n
        spec = insts[0].drone
        if any(i.n != n for i in insts):
            raise ValueError("all instances in a batch need the same number of customers")
        if any(i.drone != spec for i in insts):
            raise ValueError("all instances in a batch need the same drone spec")

        def f(x):
            return torch.as_tensor(np.stack(x), dtype=dtype, device=device)

        tw = [np.vstack([[0.0, i.horizon], i.tw]) for i in insts]
        return cls(
            time=f([i.routing.time for i in insts]),
            demand=f([np.concatenate([[0.0], i.demand]) for i in insts]),
            tw=f(tw),
            coords=f([i.points for i in insts]),
            wind=f([i.wind for i in insts]),
            n_drones=torch.as_tensor([i.n_drones for i in insts], device=device),
            horizon=torch.as_tensor([i.horizon for i in insts], dtype=dtype, device=device),
            drone=spec,
        )


def max_sortie_len(batch: Batch) -> int:
    """Upper bound on customers per sortie: max_payload / smallest demand."""
    n = batch.n_nodes - 1
    dmin = float(batch.demand[:, 1:].min())
    return int(min(n, math.floor((batch.drone.max_payload + TOL) / dmin) + 1))


class DroneEnv:
    def __init__(self, batch: Batch, pomo: int, penalty_factor: float = 2.0):
        self.batch = batch
        self.B, self.N = batch.size, batch.n_nodes
        self.n = self.N - 1
        self.P = pomo
        self.dev = batch.device
        self.dtype = batch.time.dtype
        spec = batch.drone
        self.spec = spec
        self.L = max_sortie_len(batch)
        self.K = int(batch.n_drones.max())
        self.time = batch.time
        self.demand = batch.demand
        self.early = batch.tw[..., 0]
        self.late = batch.tw[..., 1]
        self.horizon = batch.horizon
        self.t_out = batch.time[:, 0, :]  # (B, N) depot -> j
        self.t_back = batch.time[:, :, 0]  # (B, N) j -> depot
        self.bi = torch.arange(self.B, device=self.dev)[:, None]  # (B, 1)
        round_trip = (self.t_out + self.t_back)[:, 1:].amax(1)
        self.penalty = penalty_factor * round_trip  # (B,) per unserved customer
        self.is_cust = torch.ones(self.N, dtype=torch.bool, device=self.dev)
        self.is_cust[0] = False
        self.reset()

    # ----- energy -----
    def pw(self, m):
        """Power in Wh per minute at payload m (kg)."""
        s = self.spec
        return s.power_coef * (s.empty_mass + m) ** 1.5 / 60.0

    # ----- state -----
    def reset(self):
        B, P, N, L, K = self.B, self.P, self.N, self.L, self.K
        z = dict(device=self.dev, dtype=self.dtype)
        self.served = torch.zeros(B, P, N, dtype=torch.bool, device=self.dev)
        ready = torch.zeros(B, P, K, **z)
        absent = torch.arange(K, device=self.dev)[None, :] >= self.batch.n_drones[:, None]
        self.ready = ready.masked_fill(absent[:, None, :], math.inf)
        self.drone = torch.zeros(B, P, dtype=torch.long, device=self.dev)
        self.open = torch.zeros(B, P, dtype=torch.bool, device=self.dev)
        self.cur = torch.zeros(B, P, dtype=torch.long, device=self.dev)
        self.t = torch.zeros(B, P, **z)  # time after service at the current customer
        self.payload = torch.zeros(B, P, **z)
        self.seg_mass = torch.zeros(B, P, L, **z)
        self.seg_tau = torch.zeros(B, P, L, **z)
        self.nseg = torch.zeros(B, P, dtype=torch.long, device=self.dev)
        self.flight = torch.zeros(B, P, **z)
        self.energy = torch.zeros(B, P, **z)
        self.n_left = torch.full((B, P), self.n, dtype=torch.long, device=self.dev)
        self.done = torch.zeros(B, P, dtype=torch.bool, device=self.dev)
        self.failed = torch.zeros(B, P, dtype=torch.bool, device=self.dev)
        self.unserved = torch.zeros(B, P, dtype=torch.long, device=self.dev)
        self.actions: list[torch.Tensor] = []
        self._update()
        return self.mask

    def _candidates(self) -> dict:
        """Timing, energy and feasibility of visiting every node j next, shape (B, P, N)."""
        s = self.spec
        early, late = self.early[:, None, :], self.late[:, None, :]
        d = self.demand[:, None, :]
        # Fresh sortie on the drone that is ready first, departing just in time.
        k = self.ready.argmin(-1)  # first minimum = lowest index on ties
        r = self.ready.gather(-1, k[..., None])  # (B, P, 1)
        t_out = self.t_out[:, None, :]
        depart = torch.maximum(r, early - t_out)
        a_new = depart + t_out
        # Continue the open sortie from the current customer.
        leg_open = self.time[self.bi, self.cur]  # (B, P, N)
        a_open = self.t[..., None] + leg_open
        op = self.open[..., None]
        leg = torch.where(op, leg_open, t_out)
        a = torch.where(op, a_open, a_new)
        wait = (early - a).clamp_min(0.0)
        finish = torch.maximum(a, early) + s.service_min
        back = self.t_back[:, None, :]
        land = finish + back
        # Exact sortie energy with j appended (earlier segments now also carry d_j).
        prev = (self.pw(self.seg_mass[..., None] + d[:, :, None, :])
                * self.seg_tau[..., None]).sum(2)
        energy = prev + self.pw(d) * (leg + wait + s.service_min) + self.pw(0.0) * back
        ok = (
            ~self.served
            & self.is_cust
            & (self.payload[..., None] + d <= s.max_payload + TOL)
            & (a <= late + TOL)
            & (energy <= s.usable_wh + TOL)
            & (land <= self.horizon[:, None, None] + TOL)
            & (self.nseg < self.L)[..., None]
        )
        return dict(k=k, leg=leg, a=a, wait=wait, finish=finish, energy=energy, ok=ok)

    def _update(self):
        c = self._candidates()
        any_ok = c["ok"].any(-1)
        active = ~self.done
        complete = active & ~self.open & (self.n_left == 0)
        fail = active & ~self.open & (self.n_left > 0) & ~any_ok
        self.unserved = torch.where(fail, self.n_left, self.unserved)
        self.failed |= fail
        self.done |= complete | fail
        mask = c["ok"] & ~self.done[..., None]
        depot_ok = (self.open & ~self.done) | self.done
        mask[..., 0] = depot_ok
        self.mask = mask
        self._cand = c

    def step(self, action: torch.Tensor):
        """Apply actions (B, P). Finished rollouts ignore their action."""
        s = self.spec
        active = ~self.done
        legal = self.mask.gather(-1, action[..., None]).squeeze(-1)
        if bool((active & ~legal).any()):
            raise ValueError("masked action taken")
        c = self._cand
        self.actions.append(torch.where(active, action, torch.full_like(action, -1)))
        visit = active & (action > 0)
        close = active & (action == 0)

        # --- close the open sortie ---
        if bool(close.any()):
            back = self.t_back.gather(1, self.cur)  # (B, P)
            e_close = (self.pw(self.seg_mass) * self.seg_tau).sum(-1) + self.pw(0.0) * back
            land = self.t + back
            ready_new = self.ready.scatter(-1, self.drone[..., None],
                                           (land + s.swap_min)[..., None])
            self.ready = torch.where(close[..., None], ready_new, self.ready)
            self.flight = torch.where(close, self.flight + back, self.flight)
            self.energy = torch.where(close, self.energy + e_close, self.energy)
            self.open = self.open & ~close
            self.cur = torch.where(close, torch.zeros_like(self.cur), self.cur)
            self.t = torch.where(close, torch.zeros_like(self.t), self.t)
            self.payload = torch.where(close, torch.zeros_like(self.payload), self.payload)
            cl = close[..., None]
            self.seg_mass = torch.where(cl, torch.zeros_like(self.seg_mass), self.seg_mass)
            self.seg_tau = torch.where(cl, torch.zeros_like(self.seg_tau), self.seg_tau)
            self.nseg = torch.where(close, torch.zeros_like(self.nseg), self.nseg)

        # --- visit a customer ---
        if bool(visit.any()):
            j = action.clamp_min(0)[..., None]

            def g(x):
                return x.gather(-1, j).squeeze(-1)

            leg, wait, finish = g(c["leg"]), g(c["wait"]), g(c["finish"])
            d = self.demand.gather(1, action.clamp_min(0))  # (B, P)
            new = visit & ~self.open
            self.drone = torch.where(new, c["k"], self.drone)
            slot = torch.arange(self.L, device=self.dev)
            vis = visit[..., None]
            earlier = vis & (slot < self.nseg[..., None])
            this = vis & (slot == self.nseg[..., None])
            self.seg_mass = torch.where(earlier, self.seg_mass + d[..., None], self.seg_mass)
            self.seg_mass = torch.where(this, d[..., None].expand_as(self.seg_mass),
                                        self.seg_mass)
            tau = (leg + wait + s.service_min)[..., None].expand_as(self.seg_tau)
            self.seg_tau = torch.where(this, tau, self.seg_tau)
            self.nseg = self.nseg + visit.long()
            self.payload = torch.where(visit, self.payload + d, self.payload)
            hit = torch.zeros_like(self.served).scatter(-1, j, vis)
            self.served |= hit
            self.cur = torch.where(visit, action, self.cur)
            self.t = torch.where(visit, finish, self.t)
            self.flight = torch.where(visit, self.flight + leg, self.flight)
            self.n_left = self.n_left - visit.long()
            self.open = self.open | visit

        self._update()
        return self.mask

    # ----- outputs -----
    @property
    def all_done(self) -> bool:
        return bool(self.done.all())

    @property
    def reward(self) -> torch.Tensor:
        pen = self.penalty[:, None] * self.unserved.to(self.dtype)
        return -(self.flight + torch.where(self.failed, pen, torch.zeros_like(pen)))

    def pomo_start(self) -> torch.Tensor:
        """Forced first customers: rollout p starts at customer p + 1 (or any legal one)."""
        start = (torch.arange(self.P, device=self.dev) % self.n + 1).expand(self.B, self.P)
        legal = self.mask.gather(-1, start[..., None]).squeeze(-1)
        fallback = self.mask.to(torch.int8).argmax(-1)
        return torch.where(legal, start, fallback)

    def context(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Current node (B, P) and the decoder's scalar context (B, P, N_CONTEXT), float32.

        Order: remaining payload / max_payload, time / horizon, energy used / usable,
        earliest ready time of the other drones / horizon, open-sortie flag,
        fraction of customers unserved, sortie length / L.
        When no sortie is open, "time" is the ready time of the drone that flies next.
        """
        s = self.spec
        h = self.horizon[:, None]
        k = self.ready.argmin(-1)
        r_next = self.ready.gather(-1, k[..., None]).squeeze(-1)
        time = torch.where(self.open, self.t, r_next)
        other = self.ready.scatter(-1, self.drone[..., None], math.inf)
        other = torch.where(self.open[..., None], other, self.ready)
        earliest = other.amin(-1)
        earliest = torch.where(torch.isfinite(earliest), earliest, time)
        back = self.t_back.gather(1, self.cur)
        e_used = (self.pw(self.seg_mass) * self.seg_tau).sum(-1) + self.pw(0.0) * back
        e_used = torch.where(self.open, e_used, torch.zeros_like(e_used))
        ctx = torch.stack([
            (s.max_payload - self.payload) / s.max_payload,
            (time / h).clamp(0, 2),
            e_used / s.usable_wh,
            (earliest / h).clamp(0, 2),
            self.open.to(self.dtype),
            self.n_left.to(self.dtype) / self.n,
            self.nseg.to(self.dtype) / self.L,
        ], -1)
        return self.cur, ctx.float()

    def sorties(self, b: int, p: int) -> list[list[int]]:
        out, cur = [], []
        for a in self.actions:
            v = int(a[b, p])
            if v < 0:
                continue
            if v == 0:
                if cur:
                    out.append(cur)
                cur = []
            else:
                cur.append(v)
        if cur:
            out.append(cur)
        return out

    def to_solution(self, inst: Instance, b: int, p: int) -> Solution:
        return Solution.from_sorties(inst, self.sorties(b, p))
