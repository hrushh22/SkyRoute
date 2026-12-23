"""Solve an instance with a trained policy.

    sol, info = solve_neural(inst, "ckpt_best.pt", mode="sample", samples=16, augment=True)

Greedy mode runs POMO multi-start greedy decoding (one rollout per start customer, up to
`pomo`); sample mode repeats that with sampling `samples` times. With `augment`, every rollout
set runs on the 8 symmetric copies of the instance. The best rollout is checked with
`skyroute.evaluate`, the single source of truth, and returned as a Solution.
"""

from __future__ import annotations

import time
from pathlib import Path

import torch

from ..instance import Instance
from ..solution import Solution, evaluate
from .env import Batch
from .model import Policy, load_policy


def solve_neural(inst: Instance, checkpoint: str | Path | Policy, mode: str = "greedy",
                 samples: int = 16, augment: bool = True, pomo: int = 100,
                 device: str | None = None, seed: int = 0) -> tuple[Solution, dict]:
    if mode not in ("greedy", "sample"):
        raise ValueError("mode must be 'greedy' or 'sample'")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    policy = checkpoint if isinstance(checkpoint, Policy) else load_policy(checkpoint, device)
    policy = policy.to(device).eval()
    t0 = time.perf_counter()
    batch = Batch.from_instances([inst], device=device)
    aug = 8 if augment else 1
    rounds = 1 if mode == "greedy" else max(1, samples)
    gen_state = torch.get_rng_state()
    torch.manual_seed(seed)
    best_r, best_sorties, n_roll = -float("inf"), None, 0
    with torch.no_grad():
        for _ in range(rounds):
            r = policy.rollout(batch, pomo, mode, aug)
            n_roll += r.reward.numel()
            flat = int(r.reward.argmax())
            row, p = divmod(flat, r.reward.shape[1])
            val = float(r.reward[row, p])
            if val > best_r:
                best_r, best_sorties = val, r.env.sorties(row, p)
    torch.set_rng_state(gen_state)
    sol = Solution.from_sorties(inst, best_sorties)
    ev = evaluate(inst, sol)
    info = {
        "flight_min": ev.flight_min, "feasible": ev.feasible, "violations": ev.violations,
        "n_sorties": ev.n_sorties, "makespan": ev.makespan, "energy_wh": ev.energy_wh,
        "rollouts": n_roll, "seconds": time.perf_counter() - t0, "mode": mode,
        "augment": augment,
    }
    return sol, info
