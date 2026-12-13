"""Delay models (moe_lb/delay.py): `fixed` must reproduce the original FIFO queue exactly; jitter keeps the mean;
loaddep grows with imbalance; stale measurements are discarded."""
import collections, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np

from moe_lb import sim
from moe_lb.delay import DelayLine
from tests.test_train import go


def test_fixed_equals_fifo():
    for d in (0, 1, 4, 16):
        dl, q = DelayLine(d, "fixed"), collections.deque()
        for t in range(100):
            x = np.full((1, 4), t, float)
            dl.push(t, x)
            got = dl.pop(t)
            q.append(x)
            want = [q.popleft()] if len(q) > d else []
            assert len(got) == len(want) and all(np.array_equal(g, w) for g, w in zip(got, want))
        assert dl.stats()["age_max"] == d and dl.n_discarded == 0


def test_fixed_delayline_identical_in_simulator():
    """sim.run with the DelayLine in 'fixed' mode == the original constant-delay queue, bit for bit."""
    a = sim.run("fixed:u=0.001", sim.Plant(seed=3), d=8, steps=300)
    b = sim.run("fixed:u=0.001", sim.Plant(seed=3), d=8, steps=300, delay_line=DelayLine(8, "fixed"))
    assert np.array_equal(a["load"], b["load"]) and np.array_equal(a["bias"], b["bias"])


def test_jitter_keeps_mean_and_varies():
    dl = DelayLine(16, "jitter", cv=0.5, seed=0)
    lags = np.array([dl.lag() for _ in range(20000)])
    assert abs(lags.mean() - 16) < 0.3 and 6 < lags.std() < 10 and lags.max() > 40


def test_loaddep_grows_with_imbalance():
    dl = DelayLine(16, "loaddep")
    assert dl.lag(0.0) == 8 and dl.lag(0.2) == 16 and dl.lag(1.0) == 48 and dl.lag(10.0) == 64


def test_in_order_delivery_nothing_lost():
    """Like NCCL: every measurement is applied exactly once, in order; a late one holds back those behind it."""
    dl = DelayLine(4, "jitter", seed=1)
    applied, burst = [], 0
    for t in range(500):
        dl.push(t, np.full((1, 2), t, float))
        got = [int(m[0, 0]) for m in dl.pop(t)]
        burst = max(burst, len(got))
        applied += got
    assert applied == list(range(len(applied))) and dl.n_discarded == 0 and len(applied) + len(dl.pending) == 500
    assert burst > 1 and dl.stats()["age_mean"] > 4          # catch-up bursts; head-of-line blocking raises the mean age


def test_trainer_runs_with_variable_delay(tmp_path):
    for mode in ("jitter", "loaddep"):
        s, _ = go(tmp_path, "delayaware:umax=0.001", delay=4, delay_mode=mode)
        assert s["delay_mode"] == mode and s["n_applied"] > 0 and np.isfinite(s["tail_maxvio"])
