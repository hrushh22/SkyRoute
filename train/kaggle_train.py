"""Train the SkyRoute policy on a free Kaggle GPU notebook (T4 or P100), resumable.

In a Kaggle notebook (GPU on, internet on, secret HF_TOKEN added), run one cell:

    !git clone -q -b upgrade/v2 https://github.com/hrushh22/Drone-Delivery-Routing src
    !python src/train/kaggle_train.py --config n20 --hf-repo <hf-user>/skyroute-policy

What it does:
1. installs the repo (pip install -e) from the clone, cloning it first if needed;
2. reads HF_TOKEN (and optionally HF_REPO) from Kaggle secrets or the environment;
3. downloads <repo>/<run name>/ from the Hugging Face Hub if a previous session left a
   checkpoint there, so an interrupted run resumes where it stopped;
4. generates the instance pools with all CPU cores (regenerated from seeds, never uploaded);
5. trains within the session's time budget, uploading checkpoints and logs to the Hub every
   `hf.every` steps and at the end.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO_URL = "https://github.com/hrushh22/Drone-Delivery-Routing"
SESSION_HOURS = 12.0
SAFETY_HOURS = 0.75  # stop early enough to save and upload


def sh(cmd: list[str], **kw):
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, **kw)


def secret(name: str) -> str | None:
    if os.environ.get(name):
        return os.environ[name]
    try:
        from kaggle_secrets import UserSecretsClient  # only on Kaggle

        return UserSecretsClient().get_secret(name)
    except Exception:
        return None


def find_src(branch: str, work: Path) -> Path:
    here = Path(__file__).resolve().parents[1]
    if (here / "skyroute" / "rl").is_dir():
        return here
    src = work / "src"
    if not src.exists():
        sh(["git", "clone", "-q", "-b", branch, REPO_URL, str(src)])
    return src


def main(argv=None):
    t0 = time.time()
    ap = argparse.ArgumentParser(description="Resumable SkyRoute training on Kaggle")
    ap.add_argument("--config", default="n20", help="preset name in train/configs or a path")
    ap.add_argument("--hf-repo", help="Hub repo for checkpoints (or secret/env HF_REPO)")
    ap.add_argument("--repo-type", default="model", choices=["model", "dataset"])
    ap.add_argument("--branch", default="upgrade/v2")
    ap.add_argument("--work", default="/kaggle/working" if Path("/kaggle").exists() else ".")
    ap.add_argument("--hours", type=float, default=SESSION_HOURS - SAFETY_HOURS,
                    help="wall-clock budget for this whole script")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--no-install", action="store_true")
    ap.add_argument("--resume-dir", help="folder holding a previous session's ckpt_last.pt "
                    "(e.g. an attached Kaggle kernel output); used before the Hub")
    ap.add_argument("--init-from", help="name of an earlier run (e.g. n20) whose ckpt_best.pt in "
                    "--resume-dir starts this run's weights")
    args = ap.parse_args(argv)

    work = Path(args.work).resolve()
    work.mkdir(parents=True, exist_ok=True)
    src = find_src(args.branch, work)
    if not args.no_install:
        sh([sys.executable, "-m", "pip", "install", "-q", "-e", str(src), "huggingface_hub"])
    sys.path.insert(0, str(src))

    from skyroute.rl.train import load_config, train

    cfg_path = Path(args.config)
    if not cfg_path.exists():
        cfg_path = src / "train" / "configs" / f"{args.config}.json"
    cfg = load_config(cfg_path)
    name = cfg["name"]

    token = secret("HF_TOKEN")
    repo = args.hf_repo or secret("HF_REPO")
    if token:
        os.environ["HF_TOKEN"] = token
    if repo:
        os.environ["HF_REPO"] = repo
    cfg["hf"]["repo_type"] = args.repo_type
    if not cfg["hf"].get("every"):
        cfg["hf"]["every"] = 2000
    if not (token and repo):
        print("WARNING: HF_TOKEN or HF_REPO missing: checkpoints stay in this session only",
              flush=True)

    out = work / "runs" / name
    out.mkdir(parents=True, exist_ok=True)
    if args.resume_dir and not (out / "ckpt_last.pt").exists():
        found = sorted(Path(args.resume_dir).rglob(f"{name}/ckpt_last.pt"))
        if found:
            for f in found[0].parent.iterdir():
                if f.is_file():
                    shutil.copy2(f, out / f.name)
            print(f"[kaggle] resuming {name} from {found[0].parent}", flush=True)
    if token and repo and not (out / "ckpt_last.pt").exists():
        try:
            from huggingface_hub import snapshot_download

            snap = snapshot_download(repo_id=repo, repo_type=args.repo_type, token=token,
                                     allow_patterns=[f"{name}/*"],
                                     local_dir=str(work / "hub"))
            prev = Path(snap) / name
            if (prev / "ckpt_last.pt").exists():
                for f in prev.iterdir():
                    if f.is_file():
                        shutil.copy2(f, out / f.name)
                print(f"[kaggle] resuming {name} from {repo}", flush=True)
        except Exception as e:  # first run: repo or folder does not exist yet
            print(f"[kaggle] nothing to resume ({type(e).__name__})", flush=True)

    if args.init_from and args.resume_dir and not (out / "ckpt_last.pt").exists():
        found = sorted(Path(args.resume_dir).rglob(f"{args.init_from}/ckpt_best.pt"))
        if found:
            cfg["init_from"] = str(found[0])
            print(f"[kaggle] warm start from {found[0]}", flush=True)
        else:
            print(f"[kaggle] WARNING: no {args.init_from}/ckpt_best.pt under {args.resume_dir}",
                  flush=True)
    cfg["workers"] = args.workers
    # Pools are generated inside train(); count that time against the budget too.
    cfg["max_hours"] = max(0.1, args.hours - (time.time() - t0) / 3600)
    result = train(cfg, out, root=str(work))
    print(f"[kaggle] stopped at step {result['step']}; best (feasible, -flight) "
          f"= {result['best']}", flush=True)


if __name__ == "__main__":
    main()
