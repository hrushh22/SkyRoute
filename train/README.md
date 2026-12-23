# Training the SkyRoute policy on free GPUs

The policy (`skyroute/rl/`) is trained with POMO-style REINFORCE on Kaggle's free GPUs
(T4 or P100, 30 GPU hours a week, 12 hours a session). Checkpoints and logs go to a private
Hugging Face Hub repo, so a run that hits the session limit resumes in the next session.
Training instances are regenerated from seeds in every session and never uploaded.

## One-time setup

1. Hugging Face: create a free account and an access token with **write** scope
   (Settings -> Access Tokens). The repo is created on the first upload (private).
2. Kaggle: create a notebook, then in the right-hand panel
   - Session options -> Accelerator: **GPU T4 x2** or **GPU P100** (one GPU is used);
   - Session options -> Internet: **on** (needs a phone-verified account);
   - Add-ons -> Secrets: add `HF_TOKEN` (the token) and optionally `HF_REPO`
     (for example `your-hf-name/skyroute-policy`), and tick them for this notebook.

## Run (one notebook cell)

```
!git clone -q -b upgrade/v2 https://github.com/hrushh22/Drone-Delivery-Routing src
!python src/train/kaggle_train.py --config n20 --hf-repo your-hf-name/skyroute-policy
```

For a long run, use **Save Version -> Save & Run All (Commit)** so the notebook keeps running
with the browser closed. When a session ends (or you stop it), run the same cell again in a
new session: the script downloads `<repo>/<run name>/ckpt_last.pt` and continues from that
step. Do not run two sessions of the same config at the same time.

The script stops itself about 45 minutes before the 12-hour limit (`--hours`, default 11.25)
after a final validation, checkpoint and upload.

## What ends up on the Hub

`<repo>/<run name>/`: `ckpt_last.pt` (resume), `ckpt_best.pt` (best validation: highest
feasibility rate, then lowest mean flight time), `log.csv` (loss, mean and best sampled reward,
failure rate, gradient norm, seconds per step), `val.csv`, `config.json`.

## Presets (`train/configs/`)

| Config | Curriculum | Batch x POMO | Steps | Estimated T4 time |
|---|---|---|---|---|
| `smoke` | n 8-12, tiny model | 8 x 8 | 20 | CPU, under a minute of compute |
| `n20` (quick) | n = 20 | 64 x 20 | 30k | about 2 h |
| `n50` | 20 (5k) -> 50 (45k) | 64 x 50 | 50k | about 6-7 h (one session) |
| `n100_multitask` | 20 (5k) -> 50 (15k) -> n in 50..100 (60k) | 48 x 100 | 80k | about 18-22 h (two sessions) |

Every preset trains on a mix of uniform and clustered layouts (two instance pools) and
validates on seeds 9000..9127 of each layout. The hour estimates are extrapolated from CPU
timings (n = 100, batch 2 x 100 rollouts: 0.49 s per step on a laptop CPU), not measured on a
GPU: check `sec_per_step` in `log.csv` after the first few hundred steps and adjust `steps`
or `max_hours`. The three real presets together fit in about one week of Kaggle quota.

Suggested order: `n20` first to confirm the pipeline end to end (feasibility rate in
`val.csv` should climb towards 1 within a few thousand steps), then `n100_multitask`
(the main model, also used for generalisation to n = 200), and `n50` if quota remains.

## Data and seeds

Instance pools (`--config` `pools`) are generated with every CPU core at the start of each
session: about 60 instances per second per core at 128 customers, so the 9000-instance pools
of `n100_multitask` take a few minutes. A training instance is a random subset of n customers
of a pool instance (see `skyroute/rl/data.py`), so the stream of training instances is
effectively unlimited while training seeds stay in [0, 9000). Validation uses seeds
9000..9127 and test seeds start at 10000, so test instances are never seen in training.

## Running locally

```
python -m skyroute.rl.train --config train/configs/smoke.json --out runs/smoke --root runs/smoke
python -m skyroute.rl.data --bench --workers 1
python -m skyroute.rl.export_onnx --checkpoint runs/smoke/ckpt_best.pt --out runs/smoke/onnx
```

`HF_TOKEN` and `HF_REPO` in the environment enable uploads from any machine; without them
everything stays local.
