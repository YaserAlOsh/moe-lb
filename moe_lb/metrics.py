"""Balance / stability metrics on load histories. All numpy; used by the simulator, trainer and analysis."""
from __future__ import annotations

import numpy as np


def maxvio(load_frac):
    """Wang et al. MaxVio = (max_i load_i - mean load) / mean load.  load_frac [..., E] -> [...]."""
    E = load_frac.shape[-1]
    return E * load_frac.max(-1) - 1.0


def cv(load_frac):
    return load_frac.std(-1) / load_frac.mean(-1)


def drop_frac(load_frac, capacity_factor=1.25):
    """Fraction of routed token-slots that WOULD be dropped at capacity c * mean (measure-only, nothing is dropped)."""
    E = load_frac.shape[-1]
    return np.maximum(load_frac - capacity_factor / E, 0.0).sum(-1)


def sign_flip_rate(bias_hist, tol=0.0):
    """Fraction of consecutive nonzero bias increments (per expert) whose sign flips. bias_hist [T, ..., E]."""
    db = np.diff(bias_hist, axis=0)
    a, b = db[1:], db[:-1]
    both = (np.abs(a) > tol) & (np.abs(b) > tol)
    flips = both & (np.sign(a) != np.sign(b))
    return float(flips.sum() / max(both.sum(), 1))


def jitter(bias_hist):
    """Mean |increment| per expert per step (bias movement)."""
    return float(np.abs(np.diff(bias_hist, axis=0)).mean())


def settle_time(mv, start, end, thr, win=10):
    """First step t in [start, end) after which the `win`-step moving average of MaxVio stays <= thr; None if never."""
    seg = mv[start:end]
    if len(seg) < win:
        return None
    ma = np.convolve(seg, np.ones(win) / win, mode="valid")
    bad = np.where(ma > thr)[0]
    if len(bad) == 0:
        return 0
    t = bad[-1] + 1
    return None if t >= len(ma) else int(t)


def segment_summary(load_hist, bias_hist, bounds, thr=0.25, tail=0.3, capacity_factor=1.25):
    """Per-segment (between distribution shifts) stability summary. load_hist [T,(L,)E]; bounds = [0, s1, ..., T]."""
    mv = maxvio(load_hist)
    if mv.ndim > 1:
        mv = mv.mean(tuple(range(1, mv.ndim)))
    r = load_hist.shape[-1] * load_hist - 1.0
    out = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        t0 = a + int((1 - tail) * (b - a))
        out.append(dict(
            start=a, end=b,
            settle=settle_time(mv, a, b, thr),
            peak_maxvio=float(mv[a:b].max()),
            ss_maxvio=float(mv[t0:b].mean()),
            ss_rms_r=float(np.sqrt((r[t0:b] ** 2).mean())),
            ss_cv=float(cv(load_hist[t0:b]).mean()),
            ss_drop=float(drop_frac(load_hist[t0:b], capacity_factor).mean()),
            flip=sign_flip_rate(bias_hist[t0:b]) if b - t0 > 3 else float("nan"),
            jitter=jitter(bias_hist[t0:b]) if b - t0 > 3 else float("nan"),
        ))
    return out
