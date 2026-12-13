import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import pytest

from moe_lb import controllers as C, metrics as M, sim


def linear_loop(ctrl, r0, g, d, steps):
    """Noise-free linear plant r = r0 + g*(b - mean b) with measurement delay d. Returns relative-error history."""
    q, hist = [], []
    for t in range(steps):
        b = ctrl.b
        r = r0 + g * (b - b.mean(-1, keepdims=True))
        hist.append(r.copy())
        q.append((r + 1.0) / r.shape[-1])
        if len(q) > d:
            ctrl.update(q.pop(0))
    return np.array(hist)


@pytest.mark.parametrize("d", [0, 1, 4, 16])
def test_kmax_is_the_stability_boundary(d):
    # x(t+1) = x(t) - K x(t-d); characteristic poly z^{d+1} - z^d + K
    def rho(K):
        poly = np.zeros(d + 2); poly[0] = 1; poly[1] = -1; poly[-1] += K
        return np.abs(np.roots(poly)).max()
    assert rho(0.97 * C.kmax(d)) < 1.0
    assert rho(1.03 * C.kmax(d)) > 1.0
    assert C.kmax(0) == pytest.approx(2.0) and C.kmax(1) == pytest.approx(1.0)


@pytest.mark.parametrize("d", [0, 1, 4, 16])
def test_sign_rule_limit_cycle_amplitude(d):
    u, g, x = 0.01, 1.0, [0.5] * (d + 1)
    for _ in range(3000):
        x.append(x[-1] - u * g * np.sign(x[-1 - d]))
    assert np.ptp(x[-1000:]) == pytest.approx(u * g * (2 * d + 1), rel=0.02)


def test_fixed_rate_matches_formula_and_is_centered():
    c = C.FixedRate((2, 4), u=0.01)
    lf = np.array([[0.4, 0.3, 0.2, 0.1]] * 2)
    b = c.update(lf).copy()
    raw = 0.01 * np.sign(-(4 * lf - 1))
    assert np.allclose(b, raw - raw.mean(-1, keepdims=True))
    assert np.allclose(b.sum(-1), 0)


def test_bounded_step_and_deadband_hysteresis():
    c = C.DelayAware((1, 4), g_hat=5.0, d_hat=0, eta=0.5, umax=1e-3, hi=0.10, lo=0.05, smith=False)
    # inside the deadband: nothing moves
    c.update(np.array([[0.26, 0.24, 0.25, 0.25]]))          # r = +0.04, -0.04
    assert np.all(c.b == 0)
    # huge error: per-expert step bounded by umax; centering does not change differences, so the pairwise
    # bias range moves by at most 2*umax
    c.update(np.array([[0.97, 0.01, 0.01, 0.01]]))
    assert np.ptp(c.b) <= 2e-3 + 1e-12 and np.ptp(c.b) > 1.9e-3
    # hysteresis: expert 0 is now latched active; r = 0.07 is between lo and hi -> still moves
    c2 = C.DelayAware((1, 4), g_hat=5.0, d_hat=0, eta=0.5, umax=1e-3, hi=0.10, lo=0.05, smith=False)
    c2.update(np.array([[0.30, 0.2333333, 0.2333333, 0.2333333]]))     # r0 = 0.2 -> active
    b1 = c2.b.copy()
    c2.update(np.array([[0.2675, 0.2441667, 0.2441667, 0.2441667]]))   # r0 = 0.07: lo < r < hi, latched
    assert c2.active[0, 0] and not np.allclose(c2.b, b1)
    c3 = C.DelayAware((1, 4), g_hat=5.0, d_hat=0, eta=0.5, umax=1e-3, hi=0.10, lo=0.05, smith=False)
    c3.update(np.array([[0.2675, 0.2441667, 0.2441667, 0.2441667]]))   # same r0 = 0.07 from rest -> not active
    assert np.all(c3.b == 0)


@pytest.mark.parametrize("d", [1, 4, 16])
def test_smith_compensation_stabilises_delay(d):
    r0 = np.array([[0.4, -0.2, -0.1, -0.1]]); g = 8.0
    big = dict(g_hat=g, d_hat=d, eta=0.9, umax=10.0, hi=1e-6, lo=1e-7)       # K = 1.8 >> kmax(d)
    h_s = linear_loop(C.DelayAware((1, 4), smith=True, **big), r0, g, d, 400)
    h_n = linear_loop(C.DelayAware((1, 4), smith=False, **big), r0, g, d, 400)
    assert np.abs(h_s[-50:]).max() < 1e-3                    # compensated: converges although K >> kmax
    # same K without compensation (force the same k by lying about d): diverges
    bad = C.DelayAware((1, 4), smith=False, **{**big, "d_hat": 0})          # scheduled for d=0 but plant has delay d
    h_b = linear_loop(bad, r0, g, d, 400)
    assert np.abs(h_b[-50:]).max() > 1.0


@pytest.mark.parametrize("d", [0, 4, 16])
def test_gain_scheduled_rule_is_stable_without_smith(d):
    r0 = np.array([[0.4, -0.2, -0.1, -0.1]]); g = 8.0
    c = C.DelayAware((1, 4), g_hat=g, d_hat=d, eta=0.6, umax=10.0, hi=1e-6, lo=1e-7, smith=False)
    h = linear_loop(c, r0, g, d, 3000)
    assert np.abs(h[-50:]).max() < 1e-2


def test_smith_gain_mismatch_tolerance():
    r0 = np.array([[0.4, -0.2, -0.1, -0.1]]); g = 8.0; d = 4
    # true loop gain is K_nom/rho with K_nom = 2*eta = 1, so the rule tolerates under-estimating g down to rho > eta
    for rho in (0.7, 1.0, 2.0):
        c = C.DelayAware((1, 4), g_hat=rho * g, d_hat=d, eta=0.5, umax=10.0, hi=1e-6, lo=1e-7, smith=True)
        h = linear_loop(c, r0, g, d, 2000)
        assert np.abs(h[-50:]).max() < 1e-2, rho


def test_make_parser():
    c = C.make("delayaware:eta=0.3,smith=false,d_hat=4", (1, 8), g_hat=7.0)
    assert isinstance(c, C.DelayAware) and c.eta == 0.3 and c.d_hat == 4 and c.smith is False and c.g_hat == 7.0
    assert isinstance(C.make("fixed:u=0.002", (1, 8)), C.FixedRate)
    assert isinstance(C.make("none", (1, 8)), C.NoBias)


def test_metrics():
    lf = np.array([[0.4, 0.2, 0.2, 0.2]])
    assert M.maxvio(lf)[0] == pytest.approx(0.6)
    assert M.drop_frac(lf, 1.25)[0] == pytest.approx(0.4 - 1.25 / 4)
    assert M.cv(np.full((1, 4), 0.25))[0] == 0
    b = np.cumsum(np.tile([1.0, -1.0], 20))[:, None]
    assert M.sign_flip_rate(b) == 1.0
    mv = np.array([1.0] * 20 + [0.1] * 30)
    assert M.settle_time(mv, 0, 50, 0.25, win=5) in range(17, 22)


def test_sim_gain_and_determinism():
    p = sim.Plant(seed=3)
    g = sim.estimate_gain(lambda b: p.load(b[None], rng=np.random.default_rng(5), T=2 ** 16)[0], p.E)
    assert 5 < g < 20
    a = sim.run("fixed:u=0.001", sim.Plant(seed=2), steps=60)
    b = sim.run("fixed:u=0.001", sim.Plant(seed=2), steps=60)
    assert np.array_equal(a["load"], b["load"])


def test_sim_delayaware_beats_fixed_under_delay():
    """Regression for the headline sim claim at a quick scale: d=16, fixed u=1e-3 oscillates; delay-aware settles."""
    p1, p2 = sim.Plant(seed=4), sim.Plant(seed=4)
    fx = sim.run("fixed:u=0.001", p1, d=16, steps=900)
    da = sim.run("delayaware", p2, d=16, steps=900, defaults=dict(g_hat=10.0, d_hat=16))
    sf = M.segment_summary(fx["load"], fx["bias"], fx["bounds"])[0]
    sd = M.segment_summary(da["load"], da["bias"], da["bounds"])[0]
    assert sd["ss_rms_r"] < sf["ss_rms_r"]
    assert sd["settle"] is not None and sd["settle"] < 100


@pytest.mark.parametrize("d", [0, 1, 4, 16])
def test_sign_rule_limit_cycle_period(d):
    u, x = 0.01, [0.5] * (d + 1)
    for _ in range(4000):
        x.append(x[-1] - u * np.sign(x[-1 - d]))
    s = np.sign(np.array(x[-1500:]))
    gaps = np.diff(np.where(np.diff(s) != 0)[0])
    assert 2 * gaps.mean() == pytest.approx(4 * d + 2, abs=0.01)


# ---- comparator controllers from the 2026 preprints (PID(I) / ID Balancing) -------------------------------------------
def test_pidi_is_linear_integral_and_centered():
    c = C.make("pidi:k=0.01", (2, 4))
    load = np.array([[0.4, 0.3, 0.2, 0.1]] * 2)
    b = c.update(load).copy()
    r = 4 * load - 1
    np.testing.assert_allclose(b, -0.01 * (r - r.mean(-1, keepdims=True)), atol=1e-12)
    assert np.abs(b.mean(-1)).max() < 1e-12


def test_idbal_first_step_has_no_derivative_then_gate_opens_when_imbalance_grows():
    c = C.make("idbal:ki=0.01,kd=0.1", (1, 4))
    l1 = np.array([[0.30, 0.25, 0.25, 0.20]])
    e1 = -(4 * l1 - 1)
    b1 = c.update(l1).copy()
    np.testing.assert_allclose(b1, 0.01 * (e1 - e1.mean(-1, keepdims=True)), atol=1e-12)      # gate closed: e_prev = 0
    l2 = np.array([[0.40, 0.25, 0.20, 0.15]])                       # same-direction, larger imbalance -> gate open
    e2 = -(4 * l2 - 1)
    gate = (e1 * (e2 - e1)) > 0
    assert gate.any()
    b2 = c.update(l2)
    inc = 0.01 * e2 + 0.1 * gate * (e2 - e1)
    np.testing.assert_allclose(b2 - b1, inc - inc.mean(-1, keepdims=True), atol=1e-12)
    l3 = np.array([[0.28, 0.25, 0.25, 0.22]])                       # imbalance shrinks: no derivative contribution
    e3 = -(4 * l3 - 1)
    assert not ((e2 * (e3 - e2)) > 0).any()


@pytest.mark.parametrize("d", [0, 1, 4])
def test_pidi_linear_loop_obeys_kmax(d):
    r0 = np.array([[0.3, -0.1, -0.2, 0.0]])
    g = 1.0
    ok = linear_loop(C.PIDI((1, 4), k=0.9 * C.kmax(d) / g), r0, g, d, 800)
    assert np.abs(ok[-1]).max() < 1e-3                                  # converges to balance
    bad = linear_loop(C.PIDI((1, 4), k=1.25 * C.kmax(d) / g), r0, g, d, 800)
    assert np.abs(bad[-50:]).max() > 10 * np.abs(r0).max()               # oscillation grows beyond the bound
