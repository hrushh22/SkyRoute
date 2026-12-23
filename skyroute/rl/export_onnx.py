"""Export the policy to two ONNX graphs plus a JSON contract for the browser decoder.

    python -m skyroute.rl.export_onnx --checkpoint ckpt_best.pt --out docs/model

Writes encoder.onnx, decoder_step.onnx and contract.json. The browser runs the environment
loop itself (same rules as `skyroute.rl.env`): it builds the encoder inputs once, then per
step builds the context scalars and the feasibility mask and calls the decoder step.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .env import N_CONTEXT, Batch, DroneEnv
from .model import (
    N_EDGE_FEATS,
    N_GLOBAL_FEATS,
    N_NODE_FEATS,
    NEG,
    SYMMETRIES,
    Policy,
    features,
    load_policy,
)

OPSET = 17


class EncoderGraph(nn.Module):
    def __init__(self, policy: Policy):
        super().__init__()
        self.p = policy

    def forward(self, node, edge, glob):
        emb = self.p.encoder(node, edge, glob)
        gk, gv, lk, mean = self.p.decoder.precompute(emb)
        return emb, gk, gv, lk, mean


class DecoderGraph(nn.Module):
    def __init__(self, policy: Policy):
        super().__init__()
        self.p = policy

    def forward(self, emb, gk, gv, lk, mean, cur, ctx, mask):
        return self.p.decoder.step(emb, gk, gv, lk, mean, cur, ctx, mask)


ENC_IN = ["node", "edge", "glob"]
ENC_OUT = ["emb", "glimpse_k", "glimpse_v", "logit_k", "graph_mean"]
DEC_IN = ["emb", "glimpse_k", "glimpse_v", "logit_k", "graph_mean", "cur", "ctx", "mask"]
DEC_OUT = ["logp"]


def _example(policy: Policy, batch: Batch):
    node, edge, glob = features(batch)
    with torch.no_grad():
        cache = EncoderGraph(policy)(node, edge, glob)
    env = DroneEnv(batch, min(4, batch.n_nodes - 1))
    env.step(env.pomo_start())
    cur, ctx = env.context()
    return (node, edge, glob), cache, (cur, ctx, env.mask), env


def contract(policy: Policy, batch: Batch) -> dict:
    h = policy.cfg.hidden
    spec = batch.drone
    return {
        "format": "skyroute-policy/1",
        "opset": OPSET,
        "model": policy.cfg.to_dict(),
        "encoder": {
            "file": "encoder.onnx",
            "inputs": {"node": ["B", "N", N_NODE_FEATS], "edge": ["B", "N", "N", N_EDGE_FEATS],
                       "glob": ["B", N_GLOBAL_FEATS]},
            "outputs": {"emb": ["B", "N", h], "glimpse_k": ["B", "N", h],
                        "glimpse_v": ["B", "N", h], "logit_k": ["B", "N", h],
                        "graph_mean": ["B", h]},
            "dtype": "float32",
        },
        "decoder_step": {
            "file": "decoder_step.onnx",
            "inputs": {"emb": ["B", "N", h], "glimpse_k": ["B", "N", h],
                       "glimpse_v": ["B", "N", h], "logit_k": ["B", "N", h],
                       "graph_mean": ["B", h], "cur": ["B", "R", "int64"],
                       "ctx": ["B", "R", N_CONTEXT], "mask": ["B", "R", "N", "bool"]},
            "outputs": {"logp": ["B", "R", "N"]},
            "notes": f"masked entries are about {NEG:g}; action 0 = return to depot, "
                     "j >= 1 = visit customer j",
        },
        "features": {
            "nodes": "node 0 is the depot, 1..n customers (same order as the time matrix)",
            "node": [
                "x = (px - min_x) / S, S = max(range_x, range_y) over all nodes",
                "y = (py - min_y) / S",
                "demand / max_payload (depot 0)",
                "tw_start / horizon (depot 0)",
                "tw_end / horizon (depot 1)",
                "T[0,i] / horizon", "T[i,0] / horizon",
                "T[0,i] / Tmax", "T[i,0] / Tmax", "depot flag",
            ],
            "edge": ["T[i,j] / horizon", "T[i,j] / Tmax"],
            "Tmax": "largest entry of the time matrix T (minutes)",
            "glob": [
                "wind_x / airspeed", "wind_y / airspeed", "n_drones / n",
                "endurance / mean_i(T[0,i] + T[i,0]), endurance = usable_wh * 60 / "
                "(power_coef * (empty_mass + max_payload) ** 1.5) minutes",
            ],
            "augmentation": {
                "symmetries": SYMMETRIES.tolist(),
                "rule": "x' = M @ (x - 0.5, y - 0.5) + 0.5 and wind' = M @ wind; "
                        "time matrix unchanged",
            },
        },
        "context": [
            "(max_payload - payload of open sortie) / max_payload",
            "time / horizon, clipped to [0, 2]: time after service at the current customer "
            "if a sortie is open, else the ready time of the next drone",
            "energy of the open sortie if it flew home now / usable_wh (0 if none open)",
            "earliest ready time of the other drones / horizon, clipped to [0, 2] "
            "(falls back to time if there is no other drone)",
            "open-sortie flag", "unserved customers / n",
            "customers in the open sortie / L, L = min(n, floor((max_payload + 1e-6) / "
            "min demand) + 1)",
        ],
        "env": {
            "tolerance": 1e-6,
            "power_wh_per_min": "power_coef * (empty_mass + m) ** 1.5 / 60",
            "next_drone": "lowest ready time, ties to the lowest index; ready = land + swap_min",
            "departure": "max(ready, tw_start[first] - T[0, first])",
            "mask": "unserved, payload + d_j <= max_payload, arrival <= tw_end_j, sortie energy "
                    "with j (all earlier segments carry d_j too) <= usable_wh, "
                    "max(arrival, tw_start_j) + service + T[j,0] <= horizon; depot only if a "
                    "sortie is open",
            "drone_default": spec.to_dict(),
        },
    }


def export(policy: Policy, out_dir, batch: Batch, verify: bool = True) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    policy = policy.cpu().float().eval()
    batch = batch.to("cpu")
    enc_in, cache, dec_rest, env = _example(policy, batch)
    kw = dict(opset_version=OPSET, do_constant_folding=True, dynamo=False)
    torch.onnx.export(
        EncoderGraph(policy), enc_in, out / "encoder.onnx", input_names=ENC_IN,
        output_names=ENC_OUT,
        dynamic_axes={"node": {0: "B", 1: "N"}, "edge": {0: "B", 1: "N", 2: "N"},
                      "glob": {0: "B"}, **{k: {0: "B", 1: "N"} for k in ENC_OUT[:4]},
                      "graph_mean": {0: "B"}}, **kw)
    torch.onnx.export(
        DecoderGraph(policy), (*cache, *dec_rest), out / "decoder_step.onnx",
        input_names=DEC_IN, output_names=DEC_OUT,
        dynamic_axes={**{k: {0: "B", 1: "N"} for k in DEC_IN[:4]}, "graph_mean": {0: "B"},
                      "cur": {0: "B", 1: "R"}, "ctx": {0: "B", 1: "R"},
                      "mask": {0: "B", 1: "R", 2: "N"}, "logp": {0: "B", 1: "R", 2: "N"}},
        **kw)
    c = contract(policy, batch)
    if verify:
        c["verification"] = verify_onnx(policy, out, batch)
    (out / "contract.json").write_text(json.dumps(c, indent=1))
    return c


def verify_onnx(policy: Policy, out_dir, batch: Batch, steps: int = 6) -> dict:
    """Max abs difference between torch and onnxruntime over a few decoding steps."""
    import onnxruntime as ort

    out = Path(out_dir)
    enc = ort.InferenceSession(str(out / "encoder.onnx"), providers=["CPUExecutionProvider"])
    dec = ort.InferenceSession(str(out / "decoder_step.onnx"),
                               providers=["CPUExecutionProvider"])
    node, edge, glob = features(batch)
    with torch.no_grad():
        cache = EncoderGraph(policy)(node, edge, glob)
    o_cache = enc.run(None, {"node": node.numpy(), "edge": edge.numpy(), "glob": glob.numpy()})
    err_enc = max(float(np.abs(a - b.numpy()).max()) for a, b in zip(o_cache, cache,
                                                                       strict=True))
    env = DroneEnv(batch, min(4, batch.n_nodes - 1))
    env.step(env.pomo_start())
    err_dec = 0.0
    for _ in range(steps):
        if env.all_done:
            break
        cur, ctx = env.context()
        with torch.no_grad():
            lp = policy.decoder.step(*cache, cur, ctx, env.mask)
        feeds = dict(zip(DEC_IN[:5], (t.numpy() for t in cache), strict=True))
        feeds.update(cur=cur.numpy(), ctx=ctx.numpy(), mask=env.mask.numpy())
        o_lp = dec.run(None, feeds)[0]
        m = env.mask.numpy()
        err_dec = max(err_dec, float(np.abs(o_lp - lp.numpy())[m].max()))
        env.step(lp.argmax(-1))
    return {"encoder_max_abs_err": err_enc, "decoder_max_abs_err": err_dec,
            "n_nodes": batch.n_nodes, "instances": batch.size}


def main(argv=None):
    from ..generator import GeneratorConfig, generate

    ap = argparse.ArgumentParser(description="Export the policy to ONNX")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=12, help="size of the verification instance")
    args = ap.parse_args(argv)
    policy = load_policy(args.checkpoint, "cpu")
    insts = [generate(GeneratorConfig(n_customers=args.n), s) for s in (10_000, 10_001)]
    c = export(policy, args.out, Batch.from_instances(insts))
    print(json.dumps(c.get("verification", {}), indent=1))


if __name__ == "__main__":
    main()
