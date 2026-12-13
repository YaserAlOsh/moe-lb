"""Token corpora: uint16 .bin shards (FineWeb-Edu 'fw', WikiText-103 'wiki') or a synthetic two-domain generator (tests/smoke).

Batches are drawn with a seeded torch.Generator, so every controller sees the identical token stream for a given
seed (paired comparison). Validation uses fixed contiguous windows.
"""
from __future__ import annotations

import json
import os

import numpy as np
import torch


class Corpus:
    def __init__(self, tokens: np.ndarray, name=""):
        self.t, self.name = tokens, name

    def __len__(self):
        return len(self.t)

    def batch(self, B, S, gen):
        ix = torch.randint(0, len(self.t) - S - 1, (B,), generator=gen).numpy()
        x = np.stack([self.t[i:i + S] for i in ix]).astype(np.int64)
        y = np.stack([self.t[i + 1:i + 1 + S] for i in ix]).astype(np.int64)
        return torch.from_numpy(x), torch.from_numpy(y)

    def windows(self, n_windows, S):
        """Deterministic contiguous non-overlapping windows from the start of the split."""
        n = min(n_windows, (len(self.t) - 1) // S)
        x = np.stack([self.t[i * S:(i + 1) * S] for i in range(n)]).astype(np.int64)
        y = np.stack([self.t[i * S + 1:(i + 1) * S + 1] for i in range(n)]).astype(np.int64)
        return torch.from_numpy(x), torch.from_numpy(y)


def synthetic_tokens(domain: str, n: int, vocab: int, seed: int):
    """Learnable domain-specific Markov stream: next = perm_d[(cur * a_d + geometric noise) % V], 10 % uniform noise.
    Two domains have different perms and multipliers -> different token statistics -> different routing."""
    d = {"fw": 0, "wiki": 1}[domain]
    rng = np.random.default_rng(1000 + d)
    perm = rng.permutation(vocab)
    a = [5, 7][d]
    out = np.empty(n, dtype=np.uint16)
    r = np.random.default_rng(seed * 7 + d)
    cur = int(r.integers(vocab))
    noise = r.geometric(0.5, n)
    uni = r.random(n) < 0.1
    rand = r.integers(0, vocab, n)
    for i in range(n):
        cur = int(rand[i]) if uni[i] else int(perm[(cur * a + noise[i]) % vocab])
        out[i] = cur
    return out


def load_corpora(data_dir, vocab, synthetic=False, seed=0, synth_tokens=300_000):
    """Returns {name: (train Corpus, val Corpus)} for 'fw' and 'wiki'."""
    out = {}
    for name in ("fw", "wiki"):
        if synthetic:
            tr = Corpus(synthetic_tokens(name, synth_tokens, vocab, seed), name)
            va = Corpus(synthetic_tokens(name, synth_tokens // 5, vocab, seed + 99), name)
        else:
            tr = Corpus(np.memmap(os.path.join(data_dir, f"{name}_train.bin"), dtype=np.uint16, mode="r"), name)
            va = Corpus(np.memmap(os.path.join(data_dir, f"{name}_val.bin"), dtype=np.uint16, mode="r"), name)
        out[name] = (tr, va)
    return out


def parse_schedule(spec: str, steps: int):
    """'fw' | 'fw:0.34,wiki:0.33,fw:0.33' (fractions of the run) -> [(name, start, end)]; shifts = segment boundaries."""
    parts = [p.split(":") for p in spec.split(",")]
    if len(parts) == 1:
        return [(parts[0][0], 0, steps)]
    fr = np.array([float(p[1]) for p in parts])
    cut = np.round(np.cumsum(fr / fr.sum()) * steps).astype(int)
    cut[-1] = steps
    starts = [0, *cut[:-1]]
    return [(p[0], int(a), int(b)) for p, a, b in zip(parts, starts, cut)]


def domain_at(sched, step):
    for name, a, b in sched:
        if a <= step < b:
            return name
    return sched[-1][0]
