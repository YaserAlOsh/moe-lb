"""Small dropless MoE language model with DeepSeek-style routing.

Router: sigmoid affinities s = sigmoid(x W_r); top-k SELECTION on s + b (b = controller bias, a buffer, never trained);
gate weights = s of the selected experts renormalised (b NOT included).  Optional Switch-style auxiliary loss
(alpha * E * sum_i f_i P_i) for the aux-loss baseline.  Nothing is dropped: `drop_frac` is measure-only.

Numerics (lesson from Project 3: bf16 addition is not associative): expert outputs are written to a fixed
[token, router-rank] slot and summed over rank in a fixed order, so the result does not depend on the order in which
experts are processed (tested in bf16, tests/test_model.py).
"""
from __future__ import annotations

import dataclasses
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclasses.dataclass
class Cfg:
    vocab: int = 50304
    d: int = 384
    n_layer: int = 6
    n_head: int = 6
    n_expert: int = 16
    top_k: int = 2
    d_ff: int = 512
    seq: int = 256
    aux_alpha: float = 0.0
    tie: bool = True


PRESETS = {
    # ~79M total / ~30M active (with 50k vocab, tied). Vocabulary (19M) is a quarter of the parameters.
    "small": dict(),
    "tiny": dict(vocab=512, d=64, n_layer=2, n_head=4, n_expert=8, top_k=2, d_ff=96, seq=64),
}


def make_cfg(preset="small", **kw):
    return Cfg(**{**PRESETS[preset], **{k: v for k, v in kw.items() if v is not None}})


def param_counts(cfg: Cfg):
    emb = cfg.vocab * cfg.d * (1 if cfg.tie else 2)
    attn = cfg.n_layer * 4 * cfg.d * cfg.d
    expert = 3 * cfg.d * cfg.d_ff
    router = cfg.n_layer * cfg.d * cfg.n_expert
    total = emb + attn + router + cfg.n_layer * cfg.n_expert * expert
    active = emb + attn + router + cfg.n_layer * cfg.top_k * expert
    return dict(total=total, active=active, embedding=emb, experts=cfg.n_layer * cfg.n_expert * expert)


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.w, self.eps = nn.Parameter(torch.ones(d)), eps

    def forward(self, x):
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype) * self.w.to(x.dtype)


def rope(x, base=10000.0):
    B, H, S, D = x.shape
    half = D // 2
    freqs = base ** (-torch.arange(half, device=x.device, dtype=torch.float32) / half)
    ang = torch.arange(S, device=x.device, dtype=torch.float32)[:, None] * freqs[None]
    cos, sin = ang.cos().to(x.dtype), ang.sin().to(x.dtype)
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1)


class Attn(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.h = cfg.n_head
        self.qkv = nn.Linear(cfg.d, 3 * cfg.d, bias=False)
        self.o = nn.Linear(cfg.d, cfg.d, bias=False)

    def forward(self, x):
        B, S, D = x.shape
        q, k, v = self.qkv(x).view(B, S, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(rope(q), rope(k), v, is_causal=True)
        return self.o(y.transpose(1, 2).reshape(B, S, D))


class MoE(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.E, self.k, self.ff, self.alpha = cfg.n_expert, cfg.top_k, cfg.d_ff, cfg.aux_alpha
        self.router = nn.Linear(cfg.d, cfg.n_expert, bias=False)
        self.w13 = nn.Parameter(torch.randn(cfg.n_expert, cfg.d, 2 * cfg.d_ff) * cfg.d ** -0.5)
        self.w2 = nn.Parameter(torch.randn(cfg.n_expert, cfg.d_ff, cfg.d) * cfg.d_ff ** -0.5)
        self.register_buffer("bias", torch.zeros(cfg.n_expert))     # selection-only bias (set by the controller)
        self.reverse_loop = False                                   # test hook: process experts in reverse order
        self.keep_scores = False                                    # keep detached scores for gain probing
        self.last_scores = None
        self.last_topi = None
        self.keep_topi = False

    def route(self, x2d):
        logits = F.linear(x2d.float(), self.router.weight.float())
        s = torch.sigmoid(logits)
        topi = (s + self.bias.float()).topk(self.k, dim=-1).indices                # selection uses s + b
        g = s.gather(1, topi)
        g = g / g.sum(-1, keepdim=True)                                            # gate uses s only
        return s, topi, g

    def forward(self, x):
        B, S, D = x.shape
        x2d = x.reshape(-1, D)
        N = x2d.shape[0]
        s, topi, gate = self.route(x2d)
        flat = topi.reshape(-1)                                                    # position = token * k + rank
        counts = torch.bincount(flat, minlength=self.E)
        order = torch.sort(flat, stable=True).indices
        xs = x2d[order // self.k]
        sizes = counts.tolist()                                                    # one host sync per layer
        ybuf = x2d.new_empty(N * self.k, D)
        starts = [0]
        for c in sizes:
            starts.append(starts[-1] + c)
        es = range(self.E - 1, -1, -1) if self.reverse_loop else range(self.E)
        ys = [None] * self.E
        for e in es:
            a, b = starts[e], starts[e + 1]
            if b == a:
                continue
            h = xs[a:b] @ self.w13[e].to(xs.dtype)
            gt, up = h.chunk(2, -1)
            ys[e] = (F.silu(gt) * up) @ self.w2[e].to(xs.dtype)
        y_sorted = torch.cat([t for t in ys if t is not None], 0) if N else xs
        # ys are in expert order regardless of loop order -> cat in expert index order
        ybuf[order] = y_sorted.to(ybuf.dtype)
        out = (ybuf.view(N, self.k, D) * gate.unsqueeze(-1).to(ybuf.dtype)).sum(1)  # fixed rank order
        aux = x2d.new_zeros((), dtype=torch.float32)
        if self.alpha > 0:
            f = counts.float() / (N * self.k)
            P = (s / s.sum(-1, keepdim=True)).mean(0)
            aux = self.alpha * self.E * (f.detach() * P).sum()
        if self.keep_scores:
            self.last_scores = s.detach()
        if self.keep_topi:
            self.last_topi = topi.detach()
        return out.view(B, S, D), aux, counts

    @torch.no_grad()
    def probe_gain(self, delta=0.01, reps=4, seed=0):
        """Plant gain g = d(relative load)/d(bias) on the CACHED scores of the last forward (common random probes,
        no extra forward pass). Local router measurement; independent of the delayed global load signal."""
        s = self.last_scores
        N, E = s.shape
        gen = torch.Generator(device="cpu").manual_seed(seed)
        base = self._counts(s, torch.zeros(E, device=s.device))
        num = den = 0.0
        for _ in range(reps):
            db = delta * (torch.randint(0, 2, (E,), generator=gen).float() * 2 - 1).to(s.device)
            db = db - db.mean()
            dr = E * (self._counts(s, db) - base) / (N * self.k)
            num += float((dr * db).sum())
            den += float((db * db).sum())
        return num / den

    def _counts(self, s, b):
        idx = (s + self.bias.float() + b).topk(self.k, dim=-1).indices
        return torch.bincount(idx.reshape(-1), minlength=self.E).float()


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.n1, self.n2 = RMSNorm(cfg.d), RMSNorm(cfg.d)
        self.attn, self.moe = Attn(cfg), MoE(cfg)

    def forward(self, x):
        x = x + self.attn(self.n1(x))
        y, aux, counts = self.moe(self.n2(x))
        return x + y, aux, counts


class MoELM(nn.Module):
    def __init__(self, cfg: Cfg):
        super().__init__()
        self.cfg = cfg
        self.emb = nn.Embedding(cfg.vocab, cfg.d)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer))
        self.nf = RMSNorm(cfg.d)
        self.head = None if cfg.tie else nn.Linear(cfg.d, cfg.vocab, bias=False)
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)

    def moes(self):
        return [b.moe for b in self.blocks]

    @torch.no_grad()
    def set_bias(self, bias):
        """bias: array/tensor [L, E] (controller output)."""
        b = torch.as_tensor(bias, dtype=torch.float32)
        for l, m in enumerate(self.moes()):
            m.bias.copy_(b[l].to(m.bias.device))

    def forward(self, idx, targets=None):
        x = self.emb(idx)
        auxs, counts = [], []
        for blk in self.blocks:
            x, a, c = blk(x)
            auxs.append(a)
            counts.append(c)
        x = self.nf(x)
        w = self.emb.weight if self.head is None else self.head.weight
        logits = x @ w.to(x.dtype).t()
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss, torch.stack(auxs).sum(), torch.stack(counts)
