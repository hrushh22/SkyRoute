"""Training data: instance shards generated in parallel, and a sampler over them.

Generating an instance needs a visibility graph and Dijkstra on the CPU, too slow to do per
training step. Instead a process pool writes shards (npz) once; training then samples from
them on the fly.

Pools and sub-sampling: a pool instance has `n_pool` customers. A training instance with n <= n_pool
customers is a random subset of a pool instance's customers (with the depot). Time windows,
demands and zones are drawn per customer by the generator, and fastest paths between two nodes
do not depend on the other nodes, so a subset is distributed like a fresh n-customer instance
from the same config (the fleet size is recomputed with the generator's rule). This turns a
few thousand seeds into an effectively unlimited stream of distinct training instances while
the training seeds stay in [0, 9000): validation uses seeds 9000..9127 and test seeds start at
10000.

    python -m skyroute.rl.data --out shards/u128 --n-pool 128 --seeds 0 4500 --workers 4
    python -m skyroute.rl.data --bench
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, fields
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

from ..energy import DroneSpec
from ..generator import GeneratorConfig, generate
from ..instance import Instance, Routing
from .env import Batch

TRAIN_SEED_LIMIT = 9_000
VAL_SEEDS = (9_000, 9_128)
TEST_SEED_START = 10_000


def config_to_dict(cfg: GeneratorConfig) -> dict:
    return asdict(cfg)


def config_from_dict(d: dict) -> GeneratorConfig:
    d = dict(d)
    drone = DroneSpec(**d.pop("drone", {}))
    names = {f.name for f in fields(GeneratorConfig)}
    kw = {k: (tuple(v) if isinstance(v, list) else v) for k, v in d.items() if k in names}
    return GeneratorConfig(**kw, drone=drone)


def _arrays(inst: Instance) -> dict:
    return dict(
        time=inst.routing.time,
        coords=inst.points,
        demand=np.concatenate([[0.0], inst.demand]),
        tw=np.vstack([[0.0, inst.horizon], inst.tw]),
        wind=inst.wind,
        horizon=inst.horizon,
        n_drones=inst.n_drones,
        zones=json.dumps([z.tolist() for z in inst.zones]),
    )


def _make_shard(job) -> dict:
    cfg_dict, seeds, dtype = job
    cfg = config_from_dict(cfg_dict)
    rows = [_arrays(generate(cfg, int(s))) for s in seeds]
    out = {k: np.stack([r[k] for r in rows]) for k in rows[0] if k != "zones"}
    for k in ("time", "coords", "demand", "tw", "wind", "horizon"):
        out[k] = out[k].astype(dtype)
    out["zones"] = np.array([r["zones"] for r in rows])
    out["seeds"] = np.asarray(seeds, dtype=np.int64)
    return out


def write_shards(out_dir, cfg: GeneratorConfig, seed_start: int, count: int,
                 shard_size: int = 250, workers: int = 4, dtype=np.float32,
                 allow_eval_seeds: bool = False, verbose: bool = True) -> list[Path]:
    """Generate instances for seeds [seed_start, seed_start + count) into npz shards."""
    if not allow_eval_seeds and (seed_start < 0 or seed_start + count > TRAIN_SEED_LIMIT):
        raise ValueError(f"training seeds must lie in [0, {TRAIN_SEED_LIMIT})")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {"generator": config_to_dict(cfg), "seed_start": seed_start, "count": count}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=1))
    jobs, paths = [], []
    for i, s0 in enumerate(range(seed_start, seed_start + count, shard_size)):
        path = out_dir / f"shard_{i:04d}.npz"
        paths.append(path)
        if path.exists():  # resumable
            continue
        seeds = list(range(s0, min(s0 + shard_size, seed_start + count)))
        jobs.append((path, (config_to_dict(cfg), seeds, dtype)))
    if not jobs:
        return paths
    t0 = time.time()
    done = 0
    if workers <= 1:
        results = (_make_shard(j) for _, j in jobs)
    else:
        pool = get_context("spawn").Pool(workers)
        results = pool.imap(_make_shard, [j for _, j in jobs])
    try:
        for (path, job), arr in zip(jobs, results, strict=True):
            tmp = path.with_suffix(".tmp.npz")
            np.savez(tmp, **arr)
            tmp.rename(path)
            done += len(job[1])
            if verbose:
                rate = done / (time.time() - t0)
                print(f"[data] {path.name}: {done} instances, {rate:.1f}/s", flush=True)
    finally:
        if workers > 1:
            pool.close()
            pool.join()
    return paths


def load_shards(path) -> dict:
    """Concatenate every shard in a directory (or one npz file) into numpy arrays."""
    path = Path(path)
    files = sorted(path.glob("shard_*.npz")) if path.is_dir() else [path]
    files = [f for f in files if ".tmp" not in f.name]
    if not files:
        raise FileNotFoundError(f"no shards in {path}")
    parts = [dict(np.load(f)) for f in files]
    out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    meta_file = path / "meta.json" if path.is_dir() else None
    out["meta"] = json.loads(meta_file.read_text()) if meta_file and meta_file.exists() else {}
    return out


def instance_from_arrays(a: dict, i: int, drone: DroneSpec, name: str = "") -> Instance:
    """Rebuild instance i of a shard, reusing its stored time matrix (no Dijkstra)."""
    inst = Instance(
        depot=a["coords"][i, 0], customers=a["coords"][i, 1:], demand=a["demand"][i, 1:],
        tw=a["tw"][i, 1:], zones=[np.asarray(z) for z in json.loads(str(a["zones"][i]))],
        wind=a["wind"][i], n_drones=int(a["n_drones"][i]), horizon=float(a["horizon"][i]),
        drone=drone, name=name or f"seed{int(a['seeds'][i])}",
    )
    t = np.asarray(a["time"][i], dtype=np.float64)
    inst.__dict__["routing"] = Routing(time=t, dist=None, graph_nodes=None, pred=None)
    return inst


class ShardDataset(torch.utils.data.Dataset):
    """Full pool instances as dicts of tensors (use with a DataLoader for fixed-n training)."""

    def __init__(self, path):
        self.a = load_shards(path)
        self.drone = DroneSpec(**self.a["meta"].get("generator", {}).get("drone", {}))

    def __len__(self) -> int:
        return len(self.a["seeds"])

    def __getitem__(self, i: int) -> dict:
        keys = ("time", "coords", "demand", "tw", "wind", "horizon", "n_drones")
        return {k: torch.as_tensor(self.a[k][i]) for k in keys}

    def batch(self, items: list[dict] | dict) -> Batch:
        if isinstance(items, list):
            items = torch.utils.data.default_collate(items)
        return Batch(drone=self.drone, **items)


class InstancePool:
    """In-memory pool that samples random customer subsets as training batches."""

    def __init__(self, paths, device="cpu"):
        if isinstance(paths, (str, Path)):
            paths = [paths]
        arrs = [load_shards(p) for p in paths]
        cfgs = [config_from_dict(a["meta"]["generator"]) for a in arrs]
        self.drone = cfgs[0].drone
        if any(c.drone != self.drone for c in cfgs):
            raise ValueError("pools must share the drone spec")
        if any(c.horizon != cfgs[0].horizon for c in cfgs):
            raise ValueError("pools must share the horizon")
        self.n_pool = min(a["coords"].shape[1] - 1 for a in arrs)
        m = self.n_pool + 1

        def cat(k):
            return torch.as_tensor(np.concatenate([a[k][:, :m] for a in arrs]), device=device)

        self.time = torch.as_tensor(
            np.concatenate([a["time"][:, :m, :m] for a in arrs]), device=device)
        self.coords, self.demand, self.tw = cat("coords"), cat("demand"), cat("tw")
        self.wind = torch.as_tensor(np.concatenate([a["wind"] for a in arrs]), device=device)
        self.horizon = torch.as_tensor(np.concatenate([a["horizon"] for a in arrs]),
                                       device=device)
        fixed = np.concatenate([np.full(len(a["seeds"]), c.n_drones or 0)
                                for a, c in zip(arrs, cfgs, strict=True)])
        self.fixed_fleet = torch.as_tensor(fixed, device=device)
        self.size = len(self.time)
        self.device = device

    def sample(self, batch_size: int, n: int, generator: torch.Generator | None = None,
               device=None, dtype=torch.float64) -> Batch:
        if n > self.n_pool:
            raise ValueError(f"n={n} exceeds pool size {self.n_pool}")
        dev = self.device
        ids = torch.randint(self.size, (batch_size,), generator=generator, device=dev)
        perm = torch.rand(batch_size, self.n_pool, generator=generator, device=dev).argsort(1)
        nodes = torch.cat([torch.zeros(batch_size, 1, dtype=torch.long, device=dev),
                           perm[:, :n] + 1], 1)  # (B, N)
        t = self.time[ids]
        t = t.gather(1, nodes[:, :, None].expand(-1, -1, t.shape[2]))
        t = t.gather(2, nodes[:, None, :].expand(-1, n + 1, -1))
        coords = self.coords[ids].gather(1, nodes[:, :, None].expand(-1, -1, 2))
        tw = self.tw[ids].gather(1, nodes[:, :, None].expand(-1, -1, 2))
        demand = self.demand[ids].gather(1, nodes)
        fixed = self.fixed_fleet[ids]
        rule = torch.full_like(fixed, max(2, math.ceil(n / 10)))
        n_drones = torch.where(fixed > 0, fixed, rule)
        b = Batch(time=t, demand=demand, tw=tw, coords=coords, wind=self.wind[ids],
                  n_drones=n_drones, horizon=self.horizon[ids], drone=self.drone)
        return b.to(device=device or dev, dtype=dtype)


def bench(ns=(20, 50, 100), count: int = 40, workers: int = 1, layout="uniform") -> dict:
    """Instances per second for a single process (or a pool when workers > 1)."""
    out = {}
    for n in ns:
        cfg = GeneratorConfig(n_customers=n, layout=layout)
        t0 = time.time()
        if workers <= 1:
            for s in range(count):
                _ = generate(cfg, s).routing.time
        else:
            with get_context("spawn").Pool(workers) as pool:
                per = max(1, count // workers)
                jobs = [(config_to_dict(cfg), list(range(s, min(s + per, count))), np.float32)
                        for s in range(0, count, per)]
                pool.map(_make_shard, jobs)
        out[n] = count / (time.time() - t0)
        print(f"n={n}: {out[n]:.1f} instances/s ({workers} worker(s))", flush=True)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out")
    ap.add_argument("--n-pool", type=int, default=128)
    ap.add_argument("--layout", default="uniform")
    ap.add_argument("--seeds", type=int, nargs=2, default=(0, 4500), metavar=("START", "END"))
    ap.add_argument("--shard-size", type=int, default=250)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--bench-count", type=int, default=40)
    args = ap.parse_args(argv)
    if args.bench:
        bench(count=args.bench_count, workers=args.workers if args.workers > 1 else 1,
              layout=args.layout)
        return
    cfg = GeneratorConfig(n_customers=args.n_pool, layout=args.layout)
    s0, s1 = args.seeds
    write_shards(args.out, cfg, s0, s1 - s0, args.shard_size, args.workers)


if __name__ == "__main__":
    main()
