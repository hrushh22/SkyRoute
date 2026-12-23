"""POMO-style REINFORCE training of the routing policy.

    python -m skyroute.rl.train --config train/configs/n20.json --out runs/n20

Config (JSON, or YAML if PyYAML is installed), see train/configs/ for presets:
  pools: list of {dir, generator: GeneratorConfig fields, seeds: [start, end)} - generated
         with a process pool if the directory has no shards yet;
  curriculum: list of {n: int | [int, ...], steps} phases run in order (a list of n samples
         one size per step: multitask);
  batch_size, pomo_size, lr, lr_decay ({at: [steps], factor}), grad_clip, penalty_factor, amp;
  model: ModelConfig fields; val: {n: [...], layouts: [...], seeds: [9000, 9128], every, aug};
  log_every, save_every, max_hours; hf: {repo, repo_type, every} (needs HF_TOKEN).
init_from: optional checkpoint path; its model weights start a fresh run (same model config).

Outputs in --out: log.csv, val.csv, ckpt_last.pt, ckpt_best.pt, config.json. A run resumes
from ckpt_last.pt when it exists.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch

from ..solution import evaluate
from .data import (
    VAL_SEEDS,
    InstancePool,
    config_from_dict,
    instance_from_arrays,
    load_shards,
    write_shards,
)
from .env import Batch
from .model import ModelConfig, Policy, pomo_loss

DEFAULTS = {
    "name": "run",
    "seed": 0,
    "pools": [],
    "curriculum": [{"n": 20, "steps": 1000}],
    "batch_size": 64,
    "pomo_size": 100,
    "lr": 1e-4,
    "weight_decay": 0.0,
    "lr_decay": {"at": [], "factor": 0.1},
    "grad_clip": 1.0,
    "penalty_factor": 2.0,
    "amp": True,
    "model": {},
    "val": {"n": [20], "layouts": ["uniform"], "seeds": list(VAL_SEEDS), "every": 500,
            "aug": 1, "batch": 64},
    "log_every": 50,
    "save_every": 500,
    "max_hours": None,
    "workers": 4,
    "hf": {"repo": None, "repo_type": "model", "every": 2000},
}


def load_config(path) -> dict:
    text = Path(path).read_text()
    if str(path).endswith((".yaml", ".yml")):
        import yaml  # optional dependency

        cfg = yaml.safe_load(text)
    else:
        cfg = json.loads(text)
    out = json.loads(json.dumps(DEFAULTS))
    for k, v in cfg.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k].update(v)
        else:
            out[k] = v
    return out


def phase_at(curriculum: list[dict], step: int) -> dict:
    total = 0
    for ph in curriculum:
        total += ph["steps"]
        if step < total:
            return ph
    return curriculum[-1]


def total_steps(cfg: dict) -> int:
    return sum(ph["steps"] for ph in cfg["curriculum"])


def lr_at(cfg: dict, step: int) -> float:
    k = sum(step >= s for s in cfg["lr_decay"].get("at", []))
    return cfg["lr"] * cfg["lr_decay"].get("factor", 0.1) ** k


# ----- data -----
def build_pools(cfg: dict, root: Path, verbose=True) -> list[InstancePool]:
    pools = []
    for spec in cfg["pools"]:
        d = Path(spec["dir"])
        d = d if d.is_absolute() else root / d
        gen = config_from_dict(spec.get("generator", {}))
        s0, s1 = spec.get("seeds", [0, 4000])
        write_shards(d, gen, s0, s1 - s0, spec.get("shard_size", 250), cfg["workers"],
                     verbose=verbose)
        pools.append(InstancePool(d))
    if not pools:
        raise ValueError("config has no pools")
    return pools


def build_val(cfg: dict, out: Path, workers: int) -> list[tuple[str, list, Batch]]:
    """Fixed validation sets (seeds 9000..9127), stored once as float64 shards."""
    v = cfg["val"]
    base = cfg["pools"][0].get("generator", {})
    sets = []
    for layout in v.get("layouts", ["uniform"]):
        for n in v["n"]:
            gen = config_from_dict({**base, "n_customers": n, "layout": layout})
            d = out / "val" / f"{layout}_n{n}"
            s0, s1 = v["seeds"]
            write_shards(d, gen, s0, s1 - s0, 64, workers, dtype=np.float64,
                         allow_eval_seeds=True, verbose=False)
            a = load_shards(d)
            insts = [instance_from_arrays(a, i, gen.drone) for i in range(len(a["seeds"]))]
            sets.append((f"{layout}_n{n}", insts, Batch.from_instances(insts)))
    return sets


@torch.no_grad()
def validate(policy: Policy, sets, cfg: dict, device) -> dict:
    """Greedy POMO (+ optional augmentation); best rollout per instance, checked by evaluate."""
    policy.eval()
    v = cfg["val"]
    out = {}
    for name, insts, batch in sets:
        flights, feas = [], []
        t0 = time.time()
        for s in range(0, batch.size, v.get("batch", 64)):
            idx = torch.arange(s, min(s + v.get("batch", 64), batch.size))
            b = batch.index(idx).to(device)
            aug = v.get("aug", 1)
            r = policy.rollout(b, cfg["pomo_size"], "greedy", aug, cfg["penalty_factor"],
                               cfg["amp"])
            B = len(idx)
            rew = r.reward.view(aug, B, -1).permute(1, 0, 2).reshape(B, -1)
            best = rew.argmax(1)
            for i in range(B):
                a, p = divmod(int(best[i]), r.reward.shape[1])
                inst = insts[int(idx[i])]
                ev = evaluate(inst, r.env.to_solution(inst, a * B + i, p))
                feas.append(ev.feasible)
                if ev.feasible:
                    flights.append(ev.flight_min)
        out[f"{name}/flight"] = float(np.mean(flights)) if flights else float("nan")
        out[f"{name}/feasible"] = float(np.mean(feas))
        out[f"{name}/sec"] = time.time() - t0
    policy.train()
    return out


# ----- checkpoints and logs -----
def save_ckpt(path: Path, policy, optim, scaler, step, cfg, best):
    tmp = path.with_suffix(".tmp")
    torch.save({
        "model": policy.state_dict(), "optim": optim.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
        "step": step, "model_cfg": policy.cfg.to_dict(), "config": cfg, "best": best,
        "rng": {"torch": torch.get_rng_state(), "numpy": np.random.get_state(),
                "python": random.getstate()},
    }, tmp)
    tmp.replace(path)


def append_csv(path: Path, row: dict):
    new = not path.exists()
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def hf_upload(out: Path, cfg: dict, verbose=True) -> bool:
    repo = os.environ.get("HF_REPO") or cfg["hf"].get("repo")
    token = os.environ.get("HF_TOKEN")
    if not (repo and token):
        return False
    try:
        from huggingface_hub import HfApi

        api = HfApi(token=token)
        rtype = cfg["hf"].get("repo_type", "model")
        api.create_repo(repo, repo_type=rtype, private=True, exist_ok=True)
        api.upload_folder(folder_path=str(out), repo_id=repo, repo_type=rtype,
                          path_in_repo=cfg["name"], ignore_patterns=["val/*", "*.tmp"],
                          commit_message=f"{cfg['name']}: checkpoint")
        if verbose:
            print(f"[hf] uploaded {out} to {repo}/{cfg['name']}", flush=True)
        return True
    except Exception as e:  # never let an upload kill a training run
        print(f"[hf] upload failed: {e}", flush=True)
        return False


# ----- main loop -----
def train(cfg: dict, out, device=None, max_steps: int | None = None, root=".",
          verbose=True) -> dict:
    t_start = time.time()  # the time budget includes pool generation
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    root = Path(root)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    amp = bool(cfg["amp"]) and device.type == "cuda"
    cfg = {**cfg, "amp": amp}
    (out / "config.json").write_text(json.dumps(cfg, indent=1))
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    random.seed(cfg["seed"])

    pools = build_pools(cfg, root, verbose)
    val_sets = build_val(cfg, out, cfg["workers"]) if cfg["val"].get("every") else []
    policy = Policy(ModelConfig(**cfg["model"])).to(device)
    optim = torch.optim.Adam(policy.parameters(), lr=cfg["lr"],
                             weight_decay=cfg["weight_decay"])
    scaler = torch.amp.GradScaler("cuda") if amp else None
    step, best = 0, None
    last = out / "ckpt_last.pt"
    init = cfg.get("init_from")
    if init and not last.exists():  # warm start: weights only, fresh optimizer and step count
        policy.load_state_dict(torch.load(init, map_location=device,
                                          weights_only=False)["model"])
        if verbose:
            print(f"[train] warm start from {init}", flush=True)
    if last.exists():
        ck = torch.load(last, map_location=device, weights_only=False)
        policy.load_state_dict(ck["model"])
        optim.load_state_dict(ck["optim"])
        if scaler is not None and ck.get("scaler"):
            scaler.load_state_dict(ck["scaler"])
        step, best = ck["step"], ck.get("best")
        torch.set_rng_state(ck["rng"]["torch"])
        np.random.set_state(ck["rng"]["numpy"])
        random.setstate(ck["rng"]["python"])
        if verbose:
            print(f"[train] resumed at step {step}", flush=True)

    end = total_steps(cfg) if max_steps is None else min(total_steps(cfg), step + max_steps)
    max_sec = cfg["max_hours"] * 3600 if cfg.get("max_hours") else None
    acc = {"loss": 0.0, "reward": 0.0, "best": 0.0, "fail": 0.0, "gnorm": 0.0, "k": 0}
    t_log = time.time()
    hist = []
    policy.train()
    while step < end:
        ph = phase_at(cfg["curriculum"], step)
        ns = ph["n"] if isinstance(ph["n"], list) else [ph["n"]]
        n = random.choice(ns)
        cands = [p for p in pools if p.n_pool >= n]
        if not cands:
            raise ValueError(f"no pool has at least {n} customers")
        pool = random.choice(cands)
        bs = ph.get("batch_size", cfg["batch_size"])
        batch = pool.sample(bs, n, device=device)
        for g in optim.param_groups:
            g["lr"] = lr_at(cfg, step)

        r = policy.rollout(batch, cfg["pomo_size"], "sample", 1, cfg["penalty_factor"], amp)
        loss = pomo_loss(r)
        optim.zero_grad(set_to_none=True)
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optim)
            gn = torch.nn.utils.clip_grad_norm_(policy.parameters(), cfg["grad_clip"])
            scaler.step(optim)
            scaler.update()
        else:
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(policy.parameters(), cfg["grad_clip"])
            optim.step()
        step += 1

        rew = r.reward
        acc["loss"] += float(loss.detach())
        acc["reward"] += float(rew.mean())
        acc["best"] += float(rew.max(1).values.mean())
        acc["fail"] += float(r.env.failed.float().mean())
        acc["gnorm"] += float(gn)
        acc["k"] += 1
        hist.append(float(rew.mean()))

        if step % cfg["log_every"] == 0 or step == end:
            k = acc.pop("k")
            row = {"step": step, "n": n, **{key: v / k for key, v in acc.items()},
                   "lr": lr_at(cfg, step - 1), "sec_per_step": (time.time() - t_log) / k,
                   "elapsed_h": (time.time() - t_start) / 3600}
            append_csv(out / "log.csv", row)
            if verbose:
                print("[train] " + " ".join(
                    f"{key}={v:.4g}" if isinstance(v, float) else f"{key}={v}"
                    for key, v in row.items()), flush=True)
            acc = {key: 0.0 for key in acc} | {"k": 0}
            t_log = time.time()

        out_of_time = max_sec is not None and time.time() - t_start > max_sec
        if val_sets and (step % cfg["val"]["every"] == 0 or step == end or out_of_time):
            res = validate(policy, val_sets, cfg, device)
            append_csv(out / "val.csv", {"step": step, **res})
            if verbose:
                print(f"[val] step={step} " + " ".join(f"{k}={v:.4g}" for k, v in res.items()),
                      flush=True)
            score = np.nanmean([v for k, v in res.items() if k.endswith("/flight")])
            feas = np.mean([v for k, v in res.items() if k.endswith("/feasible")])
            key = (float(feas), float(-score))
            if best is None or tuple(best) < key:
                best = key
                save_ckpt(out / "ckpt_best.pt", policy, optim, scaler, step, cfg, best)
        if step % cfg["save_every"] == 0 or step == end or out_of_time:
            save_ckpt(last, policy, optim, scaler, step, cfg, best)
        if cfg["hf"].get("every") and (step % cfg["hf"]["every"] == 0 or step == end
                                       or out_of_time):
            hf_upload(out, cfg, verbose)
        if out_of_time:
            if verbose:
                print(f"[train] time budget reached at step {step}", flush=True)
            break
    return {"step": step, "best": best, "reward_hist": hist}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Train the SkyRoute routing policy")
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device")
    ap.add_argument("--max-steps", type=int)
    ap.add_argument("--max-hours", type=float)
    ap.add_argument("--root", default=".", help="relative pool dirs are resolved here")
    ap.add_argument("--workers", type=int)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    if args.max_hours is not None:
        cfg["max_hours"] = args.max_hours
    if args.workers is not None:
        cfg["workers"] = args.workers
    train(cfg, args.out, args.device, args.max_steps, args.root)


if __name__ == "__main__":
    main()
