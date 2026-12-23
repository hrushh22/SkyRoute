"""Run a SkyRoute training session as a private Kaggle GPU job, then fetch its small outputs.

    python scripts/kaggle_job.py n20                      # push session 1 of preset n20
    python scripts/kaggle_job.py n100_multitask --session 2   # resume from session 1's output
    python scripts/kaggle_job.py n20 --status | --fetch

No credentials go to Kaggle. The job clones this public repository at the current pushed commit,
trains, and leaves checkpoints and logs in its output. A later session attaches the previous
session's output as an input and resumes from it. `--fetch` downloads checkpoints and logs (never
the generated shards) to a local folder; uploading them to the Hugging Face Hub is a separate,
local step.

Needs the Kaggle CLI and KAGGLE_API_TOKEN (or ~/.kaggle credentials) in the environment.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO_URL = "https://github.com/hrushh22/Drone-Delivery-Routing.git"
USER = os.environ.get("KAGGLE_USER", "hmehta1199")
WORK = Path(os.environ.get("SKYROUTE_JOBS", ROOT / "runs" / "jobs"))

TEMPLATE = """\
import subprocess, sys, shutil
from pathlib import Path

COMMIT = {commit!r}
def sh(*cmd):
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)

print("code at", COMMIT, flush=True)
src = Path("/kaggle/temp/skyroute")
sh("git", "clone", "-q", {repo!r}, str(src))
sh("git", "-C", str(src), "checkout", "-q", COMMIT)
# Kaggle's own torch and numpy stay; only this package and small extras are installed.
sh(sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", str(src))
sh(sys.executable, "-m", "pip", "install", "-q", "onnx", "onnxruntime")
args = [sys.executable, str(src / "train" / "kaggle_train.py"), "--config", {config!r},
        "--work", "/kaggle/working", "--no-install", "--hours", {hours!r}]
if {init_from!r}:
    args += ["--init-from", {init_from!r}]
if Path("/kaggle/input").exists():
    args += ["--resume-dir", "/kaggle/input"]
sh(*args)
# Keep the output small: generated shards are rebuilt from seeds in every session.
shutil.rmtree("/kaggle/working/shards", ignore_errors=True)
shutil.rmtree("/kaggle/working/hub", ignore_errors=True)
"""


def git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True,
                          check=True).stdout.strip()


def kernel_name(config: str, session: int) -> str:
    return f"skyroute-{config.replace('_', '-')}-s{session}"


def push(config: str, session: int, hours: float, dry_run: bool,
         init_from: str | None = None) -> None:
    commit = git("rev-parse", "HEAD")
    if git("branch", "-r", "--contains", commit) == "":
        sys.exit("HEAD is not pushed to GitHub yet: push first, the job clones the public repo")
    name = kernel_name(config, session)
    folder = WORK / name
    folder.mkdir(parents=True, exist_ok=True)
    code = TEMPLATE.format(commit=commit, repo=REPO_URL, config=config, hours=str(hours),
                           init_from=init_from)
    (folder / "job.py").write_text(code)
    sources = [f"{USER}/{kernel_name(config, session - 1)}"] if session > 1 else []
    if init_from:  # the earlier run's kernel output provides the starting weights
        sources.append(f"{USER}/{kernel_name(init_from, 1)}")
    meta = {
        "id": f"{USER}/{name}",
        "title": name,
        "code_file": "job.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": sources,
    }
    (folder / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    print(f"{name}: code at {commit[:7]}, resumes from {sources or 'scratch'}")
    if dry_run:
        return
    # T4: the default accelerator can be a P100, which current torch builds no longer support.
    subprocess.run(["kaggle", "kernels", "push", "-p", str(folder), "--accelerator",
                    "NvidiaTeslaT4", "--timeout", str(int(12 * 3600))], check=True)


def status(config: str, session: int) -> None:
    subprocess.run(["kaggle", "kernels", "status", f"{USER}/{kernel_name(config, session)}"])


def fetch(config: str, session: int, dest: Path) -> None:
    name = kernel_name(config, session)
    out = dest / name
    out.mkdir(parents=True, exist_ok=True)
    subprocess.run(["kaggle", "kernels", "output", f"{USER}/{name}", "-p", str(out),
                    "--file-pattern", r".*\.(pt|csv|json|log|txt)$"], check=True)
    print(f"fetched into {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", help="preset name in train/configs")
    ap.add_argument("--session", type=int, default=1)
    ap.add_argument("--hours", type=float, default=11.0, help="training budget for the session")
    ap.add_argument("--init-from", help="preset name of a finished run to start weights from")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--dest", type=Path, default=ROOT / "runs" / "kaggle")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if a.status:
        status(a.config, a.session)
    elif a.fetch:
        fetch(a.config, a.session, a.dest)
    else:
        push(a.config, a.session, a.hours, a.dry_run, a.init_from)


if __name__ == "__main__":
    main()
