"""Delay models for the load measurement that drives the bias controller (used by the simulator and the trainers).

Background: the controller at step t wants the expert loads of step t, but in distributed training those loads are summed
over GPUs and arrive late. The ORIGINAL experiments impose a constant delay d with a FIFO queue (still the default in
moe_lb/train.py and moe_lb/sim.py: `delay_mode="fixed"`). This module adds two harder, more realistic cases whose
DRAWN lags have mean d (the realised age is larger, see "Arrival semantics" below):

  fixed    every measurement arrives exactly d steps late.                                   (the original setting)
  jitter   measurement from step t arrives d_t = round(d * X) steps late, X lognormal with mean 1 and coefficient of
           variation `cv` (default 0.5: d=16 -> sd 8, occasional spikes of 30+ steps). Same mean, random delay.
  loaddep  d_t = round(d * (0.5 + 2.5 * MaxVio_t)), capped at 4d: the MORE imbalanced the step, the later its
           measurement arrives (a straggler model: an overloaded expert's GPU is the slow one). d_t = d when
           MaxVio = 0.2, which is the typical late-training level, so the mean delay late in training is about d.

Arrival semantics (all modes): IN-ORDER delivery, like NCCL, which completes collectives on one communicator in the
order they were issued. The measurement of step t arrives at max(t + d_t, arrival of step t-1): a late measurement
also holds back the ones queued behind it (head-of-line blocking), and nothing overtakes. At every step the controller
receives every measurement that has arrived, oldest first: zero, one, or a burst of several. Consequence: the
REALISED age is at least d_t and on average larger than d (reported by stats()). With `fixed` this reduces exactly to
the FIFO queue (tests/test_delay.py checks it).
(A first version let late measurements be overtaken and discarded; that silently lowered both the number of updates
and the mean age, so it was replaced. The discard guard below is kept only as a safety net and never fires.)

The age of each applied measurement is recorded so the REALISED staleness (mean, 95th percentile, max) can be reported.
"""
from __future__ import annotations

import numpy as np

from . import metrics as M

MODES = ("fixed", "jitter", "loaddep")


class DelayLine:
    def __init__(self, d: int, mode: str = "fixed", cv: float = 0.5, seed: int = 0):
        assert mode in MODES, mode
        self.d, self.mode, self.cv = int(d), mode, cv
        # own random generator: must never touch the model / data RNG streams (determinism of the training runs)
        self.rng = np.random.default_rng(10_000 + seed)
        s2 = np.log(1.0 + cv ** 2)                    # lognormal with mean 1: mu = -sigma^2/2
        self._sigma, self._mu = np.sqrt(s2), -s2 / 2
        self.pending: list[tuple[int, int, np.ndarray]] = []   # (arrival_step, origin_step, load)
        self.last_applied = -1
        self.last_arrival = -1                        # in-order delivery: arrivals never decrease
        self.ages: list[int] = []
        self.n_discarded = 0

    def lag(self, maxvio: float = 0.0) -> int:
        """Delay (in steps) of a measurement taken now. `maxvio` is the current imbalance (used by loaddep only)."""
        if self.mode == "fixed":
            return self.d
        if self.mode == "jitter":
            return int(round(self.d * self.rng.lognormal(self._mu, self._sigma)))
        return int(min(round(self.d * (0.5 + 2.5 * max(maxvio, 0.0))), 4 * self.d))

    def push(self, t: int, load: np.ndarray) -> None:
        """Register the load measured at step t ([L,E] fractions)."""
        mv = float(M.maxvio(load).mean()) if self.mode == "loaddep" else 0.0
        arrival = max(t + self.lag(mv), self.last_arrival)       # cannot overtake the measurement before it
        self.last_arrival = arrival
        self.pending.append((arrival, t, load))

    def pop(self, t: int) -> list[np.ndarray]:
        """Measurements the controller receives at step t, oldest first; updates the staleness record."""
        ready = sorted((p for p in self.pending if p[0] <= t), key=lambda p: p[1])
        self.pending = [p for p in self.pending if p[0] > t]
        out = []
        for _, origin, load in ready:
            if origin < self.last_applied:           # safety net only: impossible with in-order delivery
                self.n_discarded += 1
                continue
            self.last_applied = origin
            self.ages.append(t - origin)
            out.append(load)
        return out

    def stats(self) -> dict:
        a = np.asarray(self.ages) if self.ages else np.zeros(1)
        return dict(age_mean=float(a.mean()), age_p95=float(np.percentile(a, 95)), age_max=int(a.max()),
                    n_applied=len(self.ages), n_discarded=self.n_discarded)
