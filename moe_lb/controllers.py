"""Expert-bias load controllers (numpy only, so the SAME code runs in the simulator and in real training).

Convention
  load_frac : [..., E] fraction of routed token-slots each expert received in one step (sums to 1 per row).
  r         : relative load error  r_i = E * load_frac_i - 1   (mean 0; r_i = +0.3 -> expert is 30 % over-loaded).
  bias      : added to the routing scores for top-k SELECTION only (never to gate weights).
  update(load_frac) is called once per step with the measurement the system actually has
  (already delayed by d steps if feedback is delayed) and returns the new bias.

Loop model used for the stability analysis (see docs/stability.md and tests/test_controllers.py)
  plant  :  r_i(t) ~= r*_i + g * (b_i(t) - mean b)         g = d(relative load)/d(bias) > 0   (local gain)
  sensor :  y(t) = r(t - d)                                 d >= 0 steps of measurement delay (d = 0: the load of the
                                                            step just finished is used for the next step)
  scalar loop for the sign rule: x(t+1) = x(t) - u*g*sign(x(t-d))  -> limit cycle, peak-to-peak = u g (2d+1) (exact for the noise-free scalar loop)
  scalar loop for a linear rule: x(t+1) = x(t) - K x(t-d)          -> stable iff 0 < K < 2 sin(pi / (2 (2d+1)))
"""
from __future__ import annotations

import collections
import math

import numpy as np


def kmax(d: int) -> float:
    """Largest loop gain K for which x(t+1) = x(t) - K x(t-d) is asymptotically stable."""
    return 2.0 * math.sin(math.pi / (2.0 * (2 * d + 1)))


def rel_err(load_frac: np.ndarray) -> np.ndarray:
    E = load_frac.shape[-1]
    return E * np.asarray(load_frac, dtype=np.float64) - 1.0


class Controller:
    """Base class. State is [..., E]; leading dims (e.g. layers) are independent loops."""
    name = "base"

    def __init__(self, shape):
        self.b = np.zeros(shape, dtype=np.float64)

    def update(self, load_frac):  # pragma: no cover
        raise NotImplementedError

    def center(self):
        self.b -= self.b.mean(-1, keepdims=True)    # selection is invariant to a common shift; keep b bounded


class NoBias(Controller):
    name = "none"

    def update(self, load_frac):
        return self.b


class FixedRate(Controller):
    """DeepSeek / Wang et al. 2024:  b_i += u * sign(mean_load - load_i)   (ties: no change)."""
    name = "fixed"

    def __init__(self, shape, u=1e-3):
        super().__init__(shape)
        self.u = u

    def update(self, load_frac):
        self.b += self.u * np.sign(-rel_err(load_frac))
        self.center()
        return self.b


class FixedDecay(Controller):
    """Sign rule with a diminishing rate u_n = u0 / (1 + n / tau) (the u/n-type schedule analysed by Han et al. 2025).
    Strong comparator for 'is it just a better-tuned rate?': it cannot re-adapt after a distribution shift."""
    name = "fixeddecay"

    def __init__(self, shape, u=1e-2, tau=100.0):
        super().__init__(shape)
        self.u0, self.tau, self.n = u, tau, 0

    def update(self, load_frac):
        self.b += self.u0 / (1.0 + self.n / self.tau) * np.sign(-rel_err(load_frac))
        self.n += 1
        self.center()
        return self.b


class Bounded(Controller):
    """Proportional rule with a saturated step (no deadband, no delay compensation). Ablation component."""
    name = "bounded"

    def __init__(self, shape, k=1e-2, umax=1e-3):
        super().__init__(shape)
        self.k, self.umax = k, umax

    def update(self, load_frac):
        self.b -= np.clip(self.k * rel_err(load_frac), -self.umax, self.umax)
        self.center()
        return self.b


class DelayAware(Controller):
    """Delay-aware bounded-step controller with a hysteresis deadband.

    1. Smith-style compensation (smith=True): the measurement r(t-d) does not yet contain the last d increments we
       applied. We add their predicted effect, r_hat = r_meas + g_hat * sum_{last d} dB, which removes the delay
       from the loop when g_hat ~ g and leaves K < 2 as the only constraint.
    2. Gain scheduling: loop gain K = eta * Kmax, with Kmax = 2 (compensated) or 2 sin(pi/(2(2 d_hat+1))) (not
       compensated). k = K / g_hat.  So the rule is *derived from the delay*, not from a retuned rate.
    3. Bounded step: |dB| <= umax per step (limits damage from noise / outliers / distribution shifts).
    4. Hysteresis deadband (per expert latch): an expert starts moving when |r_hat| > hi and stops when it falls
       below lo (< hi). hi is set above the measurement-noise floor, so sampling noise does not turn into bias jitter.
    """
    name = "delayaware"

    def __init__(self, shape, g_hat=5.0, d_hat=0, eta=0.5, umax=5e-3, hi=0.08, lo=0.04, smith=True):
        super().__init__(shape)
        self.g_hat, self.d_hat, self.eta, self.umax = np.asarray(g_hat, dtype=np.float64), int(d_hat), eta, umax
        self.hi, self.lo, self.smith = hi, lo, smith
        self.K = eta * (2.0 if smith else kmax(self.d_hat))      # target loop gain (fraction eta of the stability bound)
        self.active = np.zeros(shape, dtype=bool)
        self.hist = collections.deque(maxlen=max(self.d_hat, 1))   # last d applied increments

    @property
    def k(self):
        return self.K / np.asarray(self.g_hat, dtype=np.float64)

    def set_gain(self, g):
        """g: scalar or array broadcastable to [..., 1] (per-layer plant gain, re-estimated during training)."""
        self.g_hat = np.asarray(g, dtype=np.float64)

    def update(self, load_frac):
        r = rel_err(load_frac)
        if self.smith and self.d_hat > 0:
            pend = sum(self.hist) if self.hist else 0.0
            r = r + self.g_hat * pend
        thr = np.where(self.active, self.lo, self.hi)
        self.active = np.abs(r) > thr
        step = -np.clip(self.k * r, -self.umax, self.umax) * self.active
        self.b += step
        self.center()
        if self.d_hat > 0:                                   # effect on relative loads is what matters: centered
            self.hist.append(step - step.mean(-1, keepdims=True))
        return self.b


class PIDI(Controller):
    """Pure-integral controller on the LINEAR load error:  b_i += k * e_i,  e_i = (mean_load - load_i)/mean_load = -r_i.

    Comparator for the 'feedback-control' view of loss-free balancing (Hou & Yurtsever 2026, arXiv 2611.09252: the loss-free
    bias update is an integral controller; they adopt the pure-integral member with one gain, and use it with a one-step
    delay). Difference to FixedRate: the step is proportional to the error instead of sign(error).
    Rule reconstructed from the abstract/first part of the paper as read on 2026-11-26: VERIFY against the paper before citing.
    Scalar-loop stability under d steps of delay: K = k*g < 2 sin(pi/(2(2d+1))) (same linear bound as the module docstring).
    """
    name = "pidi"

    def __init__(self, shape, k=1e-3):
        super().__init__(shape)
        self.k = k

    def update(self, load_frac):
        self.b -= self.k * rel_err(load_frac)
        self.center()
        return self.b


class IDBalance(Controller):
    """ID Balancing (Jin et al. 2026, Qwen, arXiv 2609.39137): integral term scaled by the error plus a derivative term that
    acts only when the imbalance is getting worse.
        e = (mean - load)/mean ;  de = e - e_prev ;  gate = [e_prev * de > 0]
        b += ki * e + kd * gate * de ;  b -= mean(b)
    Reconstructed from the algorithm as read on 2026-11-26 (first part of the HTML): VERIFY before citing. The paper's default
    gains (ki = kd = 6e-3 per the summary I saw) were for 768 experts; with E = 16 retune on the tuning seed (suite pidtune).
    """
    name = "idbal"

    def __init__(self, shape, ki=6e-3, kd=6e-3):
        super().__init__(shape)
        self.ki, self.kd = ki, kd
        self.e_prev = np.zeros(shape, dtype=np.float64)

    def update(self, load_frac):
        e = -rel_err(load_frac)
        de = e - self.e_prev
        gate = (self.e_prev * de) > 0
        self.b += self.ki * e + self.kd * gate * de
        self.e_prev = e
        self.center()
        return self.b


def make(spec: str, shape, **defaults) -> Controller:
    """'fixed:u=0.001', 'bounded:k=0.01,umax=0.002', 'delayaware:g_hat=5,d_hat=4,eta=0.5', 'pidi:k=0.001',
    'idbal:ki=0.003,kd=0.003', 'none'."""
    name, _, rest = spec.partition(":")
    kw = dict(defaults)
    for tok in filter(None, rest.split(",")):
        k, v = tok.split("=")
        kw[k] = (v.lower() == "true") if v.lower() in ("true", "false") else float(v)
    cls = {"none": NoBias, "fixed": FixedRate, "fixeddecay": FixedDecay, "bounded": Bounded, "delayaware": DelayAware,
           "pidi": PIDI, "idbal": IDBalance}[name]
    import inspect
    ok = set(inspect.signature(cls.__init__).parameters) - {"self", "shape"}
    return cls(shape, **{k: v for k, v in kw.items() if k in ok})
