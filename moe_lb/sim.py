"""Controller-dynamics simulator: a stochastic routing plant + delayed load feedback + the REAL controller classes.

Plant: token t, expert i score s_ti = mu_i + sigma * xi_ti (xi ~ N(0,1)); an expert is selected if s_ti + b_i is in the
top-k of the token. mu is the expert 'popularity'; a distribution shift redraws (part of) mu. This captures what the
controller sees (selection counts as a function of bias) without a model. Real training validates it.
"""
from __future__ import annotations

import dataclasses

import numpy as np

from . import controllers as C
from . import metrics as M


@dataclasses.dataclass
class Plant:
    E: int = 16
    k: int = 2
    T: int = 4096                 # tokens per step per layer
    mu_sd: float = 0.06           # spread of expert popularity (score units)
    sigma: float = 0.15           # per-token score noise
    shift_rho: float = 0.0        # correlation of popularity before/after a shift (0 = fresh draw)
    L: int = 1                    # independent layers
    drift: float = 0.0            # per-step random-walk std of mu (gradual token-distribution change)
    seed: int = 0

    def __post_init__(self):
        self.rng = np.random.default_rng(self.seed)
        self.mu = self.rng.normal(0, self.mu_sd, (self.L, self.E))

    def shift(self):
        new = self.rng.normal(0, self.mu_sd, (self.L, self.E))
        self.mu = self.shift_rho * self.mu + np.sqrt(1 - self.shift_rho ** 2) * new

    def drift_step(self):
        if self.drift:
            self.mu = self.mu + self.drift * self.rng.standard_normal(self.mu.shape)

    def load(self, bias, rng=None, T=None):
        """Return load fraction [L,E] for the given bias [L,E]."""
        rng = rng or self.rng
        T = T or self.T
        out = np.empty((self.L, self.E))
        for l in range(self.L):
            s = self.mu[l] + self.sigma * rng.standard_normal((T, self.E)) + bias[l]
            idx = np.argpartition(-s, self.k - 1, axis=1)[:, :self.k]
            out[l] = np.bincount(idx.ravel(), minlength=self.E) / (T * self.k)
        return out


def estimate_gain(load_fn, E, delta=0.01, reps=4, seed=0):
    """g = d(relative load)/d(bias), by regressing common-random-number load differences on random bias probes.
    load_fn(bias [..,E]) -> load_frac [..,E] must use the SAME data/noise on every call (fixed seed)."""
    rng = np.random.default_rng(seed)
    num = den = 0.0
    base = None
    for _ in range(reps):
        db = delta * rng.choice([-1.0, 1.0], size=E)
        db -= db.mean()
        l0, l1 = load_fn(np.zeros(E)), load_fn(db)
        dr = E * (l1 - l0)
        num += float((dr * db).sum())
        den += float((db * db).sum())
    return num / den


def run(spec, plant: Plant, d=0, steps=2000, shifts=(), defaults=None, ctrl_seed=None, delay_line=None):
    """Closed loop. Returns dict(load [T,L,E], bias [T,L,E] (bias used at each step), bounds).
    delay_line: optional moe_lb.delay.DelayLine (variable / load-dependent delay); None = constant delay d (FIFO)."""
    ctrl = C.make(spec, (plant.L, plant.E), **(defaults or {}))
    shifts = sorted(shifts)
    queue, load_h, bias_h = [], [], []
    for t in range(steps):
        if t in shifts:
            plant.shift()
        plant.drift_step()
        b = ctrl.b.copy()
        l = plant.load(b)
        load_h.append(l)
        bias_h.append(b)
        if delay_line is not None:             # variable delay: apply whatever has arrived by now, oldest first
            delay_line.push(t, l)
            for m in delay_line.pop(t):
                ctrl.update(m)
            continue
        queue.append(l)
        if len(queue) > d:                     # measurement from step t-d is available now
            ctrl.update(queue.pop(0))
    return dict(load=np.array(load_h), bias=np.array(bias_h), bounds=[0, *shifts, steps], ctrl=ctrl,
                delay=delay_line.stats() if delay_line is not None else None)
