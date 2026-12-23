"""Attention encoder-decoder routing policy (POMO / RouteFinder style).

Encoder: node features -> embeddings, plus a global attribute embedding (wind, fleet size,
battery endurance) added to every node, then L pre-norm transformer layers whose attention
scores carry a learned per-head bias from the directed time matrix (MatNet-style edge bias).

Decoder: per step, a context vector [current node embedding, graph mean, env scalars] queries
the nodes through a multi-head glimpse, then a single-head pointer with tanh clipping produces
masked log-probabilities. Keys are computed once per instance and cached.

Feature definitions are the contract with the browser decoder; see `export_onnx.py`.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
from torch import nn

from .env import N_CONTEXT, Batch, DroneEnv

N_NODE_FEATS = 10
N_EDGE_FEATS = 2  # T / horizon, T / max(T); the encoder adds the transposed pair
N_GLOBAL_FEATS = 4
NEG = -1e9


@dataclass
class ModelConfig:
    hidden: int = 128
    heads: int = 8
    layers: int = 6
    ffn: int = 512
    edge_hidden: int = 16
    clip: float = 10.0
    edge_bias: bool = True  # ablation switch

    def to_dict(self) -> dict:
        return asdict(self)


# 8 symmetries of the unit square, as 2x2 matrices acting on centred coordinates.
SYMMETRIES = torch.tensor([
    [[1, 0], [0, 1]], [[0, 1], [1, 0]], [[-1, 0], [0, 1]], [[0, 1], [-1, 0]],
    [[1, 0], [0, -1]], [[0, -1], [1, 0]], [[-1, 0], [0, -1]], [[0, -1], [-1, 0]],
], dtype=torch.float32)


def features(batch: Batch, aug: int = 1) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Model inputs for `batch`, float32.

    Returns node (A*B, N, 10), edge (A*B, N, N, 2), glob (A*B, 4) with augmentation copy a of
    instance b at row a * B + b (same layout as `Batch.repeat`).

    node: x, y (bounding box of all nodes scaled to [0, 1], aspect kept), demand / max_payload,
          tw start / horizon, tw end / horizon, T[0,i] / horizon, T[i,0] / horizon,
          T[0,i] / Tmax, T[i,0] / Tmax, depot flag.
    edge: T[i,j] / horizon, T[i,j] / Tmax  (Tmax = largest entry of T).
    glob: wind_x / airspeed, wind_y / airspeed, n_drones / n,
          full-payload endurance (min) / mean depot round trip (min).
    Augmentation applies a square symmetry to the coordinates (about the box centre) and the
    wind; the time matrix is unchanged.
    """
    spec = batch.drone
    pts = batch.coords.float()
    B, N, _ = pts.shape
    lo = pts.amin(1, keepdim=True)
    scale = (pts.amax(1, keepdim=True) - lo).amax(-1, keepdim=True).clamp_min(1e-6)
    xy = (pts - lo) / scale - 0.5
    wind = batch.wind.float() / spec.airspeed
    if aug > 1:
        m = SYMMETRIES[:aug].to(pts.device)  # (A, 2, 2)
        xy = torch.einsum("bnd,aed->abne", xy, m).reshape(aug * B, N, 2)
        wind = torch.einsum("bd,aed->abe", wind, m).reshape(aug * B, 2)
    xy = xy + 0.5
    rep = (lambda t: t.repeat(aug, *([1] * (t.dim() - 1)))) if aug > 1 else (lambda t: t)
    t = batch.time.float()
    h = batch.horizon.float()[:, None]
    tmax = t.amax((1, 2))[:, None].clamp_min(1e-6)
    t_out, t_back = t[:, 0, :], t[:, :, 0]
    depot = torch.zeros(B, N, device=pts.device)
    depot[:, 0] = 1.0
    node = torch.stack([
        batch.demand.float() / spec.max_payload,
        batch.tw[..., 0].float() / h,
        batch.tw[..., 1].float() / h,
        t_out / h, t_back / h, t_out / tmax, t_back / tmax, depot,
    ], -1)
    node = torch.cat([xy, rep(node)], -1)
    edge = torch.stack([t / h[..., None], t / tmax[..., None]], -1)
    n = N - 1
    endurance = spec.usable_wh * 60.0 / float(spec.power_w(spec.max_payload))
    round_trip = (t_out + t_back)[:, 1:].mean(1).clamp_min(1e-6)
    glob = torch.stack([
        batch.n_drones.float() / n,
        endurance / round_trip,
    ], -1)
    glob = torch.cat([wind, rep(glob)], -1)
    return node, rep(edge), glob


class EncoderLayer(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        h = cfg.hidden
        self.heads = cfg.heads
        self.ln1 = nn.LayerNorm(h)
        self.qkv = nn.Linear(h, 3 * h)
        self.out = nn.Linear(h, h)
        self.ln2 = nn.LayerNorm(h)
        self.ffn = nn.Sequential(nn.Linear(h, cfg.ffn), nn.GELU(), nn.Linear(cfg.ffn, h))
        self.edge = None
        if cfg.edge_bias:
            self.edge = nn.Sequential(
                nn.Linear(2 * N_EDGE_FEATS, cfg.edge_hidden), nn.GELU(),
                nn.Linear(cfg.edge_hidden, cfg.heads),
            )

    def forward(self, x: torch.Tensor, edge: torch.Tensor) -> torch.Tensor:
        B, N, h = x.shape
        H, dk = self.heads, h // self.heads
        y = self.ln1(x)
        q, k, v = self.qkv(y).view(B, N, 3, H, dk).permute(2, 0, 3, 1, 4)
        score = q @ k.transpose(-1, -2) / math.sqrt(dk)  # (B, H, N, N)
        if self.edge is not None:
            score = score + self.edge(edge).permute(0, 3, 1, 2)
        att = torch.softmax(score, -1) @ v  # (B, H, N, dk)
        x = x + self.out(att.transpose(1, 2).reshape(B, N, h))
        return x + self.ffn(self.ln2(x))


class Encoder(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.node = nn.Linear(N_NODE_FEATS, cfg.hidden)
        self.glob = nn.Linear(N_GLOBAL_FEATS, cfg.hidden)
        self.layers = nn.ModuleList(EncoderLayer(cfg) for _ in range(cfg.layers))
        self.norm = nn.LayerNorm(cfg.hidden)

    def forward(self, node, edge, glob) -> torch.Tensor:
        x = self.node(node) + self.glob(glob)[:, None, :]
        e = torch.cat([edge, edge.transpose(1, 2)], -1)  # both directions
        for layer in self.layers:
            x = layer(x, e)
        return self.norm(x)


class Decoder(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        h = cfg.hidden
        self.heads = cfg.heads
        self.clip = cfg.clip
        self.kvl = nn.Linear(h, 3 * h, bias=False)
        self.ctx = nn.Linear(2 * h + N_CONTEXT, h)
        self.out = nn.Linear(h, h)

    def precompute(self, emb: torch.Tensor):
        """Cached glimpse keys/values, pointer keys and the graph mean."""
        gk, gv, lk = self.kvl(emb).chunk(3, -1)
        return gk, gv, lk, emb.mean(1)

    def step(self, emb, gk, gv, lk, mean, cur, ctx, mask) -> torch.Tensor:
        """Log-probs (B, R, N) for R rollouts per instance at their current state."""
        emb, gk, gv, lk, mean, ctx = (t.float() for t in (emb, gk, gv, lk, mean, ctx))
        B, R = cur.shape
        N, h = emb.shape[1], emb.shape[2]
        H, dk = self.heads, h // self.heads
        cur_emb = emb.gather(1, cur[..., None].expand(B, R, h))
        q = self.ctx(torch.cat([cur_emb, mean[:, None, :].expand(B, R, h), ctx], -1))
        neg = (~mask).float() * NEG  # (B, R, N)
        qh = q.view(B, R, H, dk).transpose(1, 2)  # (B, H, R, dk)
        kh = gk.view(B, N, H, dk).transpose(1, 2)
        vh = gv.view(B, N, H, dk).transpose(1, 2)
        s = qh @ kh.transpose(-1, -2) / math.sqrt(dk) + neg[:, None]
        g = (torch.softmax(s, -1) @ vh).transpose(1, 2).reshape(B, R, h)
        g = self.out(g)
        logits = g @ lk.transpose(1, 2) / math.sqrt(h)  # (B, R, N)
        logits = self.clip * torch.tanh(logits) + neg
        return torch.log_softmax(logits, -1)


@dataclass
class Rollout:
    reward: torch.Tensor  # (A*B, P) float64
    logp: torch.Tensor  # (A*B, P) sum of log-probs of the sampled actions
    env: DroneEnv


class Policy(nn.Module):
    def __init__(self, cfg: ModelConfig | None = None):
        super().__init__()
        self.cfg = cfg or ModelConfig()
        self.encoder = Encoder(self.cfg)
        self.decoder = Decoder(self.cfg)

    def encode(self, batch: Batch, aug: int = 1):
        node, edge, glob = features(batch, aug)
        emb = self.encoder(node, edge, glob)
        return (emb, *self.decoder.precompute(emb))

    def rollout(self, batch: Batch, pomo: int, decode: str = "sample", aug: int = 1,
                penalty_factor: float = 2.0, amp: bool = False) -> Rollout:
        """Run P = min(pomo, n) multi-start rollouts per instance (and per augmentation)."""
        P = min(pomo, batch.n_nodes - 1)
        env_batch = batch.repeat(aug) if aug > 1 else batch
        env = DroneEnv(env_batch, P, penalty_factor)
        dev_type = batch.device.type
        with torch.autocast(dev_type, enabled=amp and dev_type == "cuda"):
            cache = self.encode(batch, aug)
        env.step(env.pomo_start())
        logp = torch.zeros(env.B, P, device=batch.device)
        while not env.all_done:
            active = ~env.done
            cur, ctx = env.context()
            lp = self.decoder.step(*cache, cur, ctx, env.mask)
            if decode == "greedy":
                a = lp.argmax(-1)
            else:
                a = torch.multinomial(lp.exp().view(-1, env.N), 1).view(env.B, P)
            chosen = lp.gather(-1, a[..., None]).squeeze(-1)
            logp = logp + torch.where(active, chosen, torch.zeros_like(chosen))
            env.step(a)
        return Rollout(env.reward, logp, env)


def pomo_loss(r: Rollout) -> torch.Tensor:
    """REINFORCE with the shared POMO baseline (mean reward over the P starts)."""
    reward = r.reward.float()
    adv = reward - reward.mean(1, keepdim=True)
    return -(adv * r.logp).mean()


def load_policy(path, device="cpu") -> Policy:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    policy = Policy(ModelConfig(**ckpt["model_cfg"]))
    policy.load_state_dict(ckpt["model"])
    return policy.to(device).eval()


__all__ = ["ModelConfig", "Policy", "Rollout", "features", "load_policy", "pomo_loss"]
