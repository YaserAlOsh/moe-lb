"""Serving bridge: routing traces of trained models -> expert-offload cache statistics (Project 3 style).

A trace is ids [L, N, k]: the top-k experts chosen by each layer for each of N consecutive held-out tokens. Teacher-forced
routing equals decode-time routing for a causal model, so replaying it token by token is the batch-1 decode workload.
The LRU/LFU slot-cache logic mirrors project03's SlotBook (hits first, misses next, current experts protected).
"""
from __future__ import annotations

import collections
import gzip
import json

import numpy as np


class Cache:
    def __init__(self, E, S, evict="lru"):
        self.S, self.evict = max(1, min(S, E)), evict
        self.res, self.last, self.cnt, self.t = set(), {}, collections.defaultdict(int), 0

    def access(self, act):
        """Returns number of misses for this token's active set."""
        act = list(act)
        needed = [e for e in act if e in self.res] + [e for e in act if e not in self.res]
        prot, miss = set(act), 0
        for e in needed:
            self.t += 1
            if e not in self.res:
                miss += 1
                if len(self.res) >= self.S:
                    cands = [x for x in self.res if x not in prot]
                    if self.evict == "lru":
                        v = min(cands, key=lambda x: self.last[x])
                    else:
                        v = min(cands, key=lambda x: (self.cnt[x], self.last[x]))
                    self.res.discard(v)
                self.res.add(e)
            self.last[e] = self.t
            self.cnt[e] += 1
        return miss


def miss_rate(ids, E, S, evict="lru", warmup=64):
    """ids [L,N,k] -> miss rate over all layers/tokens after `warmup` tokens (per-layer caches of S slots)."""
    L, N, k = ids.shape
    m = a = 0
    for l in range(L):
        c = Cache(E, S, evict)
        for t in range(N):
            mi = c.access(ids[l, t].tolist())
            if t >= warmup:
                m += mi
                a += k
    return m / max(a, 1)


def locality(ids, E, window=16):
    """reuse_prev: share of a token's experts that the previous token also used; distinct_w: mean #distinct experts
    in a window of `window` consecutive tokens (per layer); usage_cv: CV of per-expert total usage."""
    L, N, k = ids.shape
    prev = ids[:, :-1, :, None] == ids[:, 1:, None, :]
    reuse = prev.any(2).mean()
    nw = N // window
    w = ids[:, :nw * window].reshape(L, nw, window * k)
    distinct = np.mean([[len(np.unique(w[l, i])) for i in range(nw)] for l in range(L)])
    cnt = np.stack([np.bincount(ids[l].ravel(), minlength=E) for l in range(L)]).astype(float)
    return dict(reuse_prev=float(reuse), **{f"distinct_w{window}": float(distinct)},
                usage_cv=float((cnt.std(1) / cnt.mean(1)).mean()))


def export_p3(ids, path, domain="wiki"):
    """Write a project03-compatible routing trace (batch 1 decode rows) so its simulator/policies can replay it."""
    L, N, k = ids.shape
    with gzip.open(path, "wt") as f:
        for t in range(N):
            for l in range(L):
                f.write(json.dumps(dict(b=1, s=t, l=l, m="decode", dom=domain, act=sorted(int(e) for e in ids[l, t]),
                                        pred={})) + "\n")
