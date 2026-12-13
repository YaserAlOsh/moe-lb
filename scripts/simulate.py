#!/usr/bin/env python3
"""Controller-dynamics sweep (CPU only, minutes). Writes results/sim/seg.csv incrementally (one row per run x segment).

  python scripts/simulate.py --out results/sim                 # full sweep (~10 min on 2 cores, estimate)
  python scripts/simulate.py --out results/sim_quick --quick   # ~1 min
"""
import argparse
import csv
import itertools
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from moe_lb import metrics as M, sim


def variants(g_nom, d):
    """(label, spec, defaults). g_hat is the calibrated gain (nominal); d_hat = true delay unless stated."""
    da = dict(g_hat=g_nom, d_hat=d)
    out = []
    for u in (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2):
        out.append((f"fixed u={u:g}", f"fixed:u={u}", {}))
    out.append(("fixeddecay u0=1e-2 tau=100", "fixeddecay:u=0.01,tau=100", {}))
    out.append(("bounded (no deadband/no smith)", "bounded:k=%g,umax=5e-3" % (0.5 * 2 * 0.5 / g_nom), {}))
    out.append(("DA full (eta=.5)", "delayaware", da))
    out.append(("DA eta=.25", "delayaware:eta=0.25", da))
    out.append(("DA eta=.9", "delayaware:eta=0.9", da))
    out.append(("DA no-smith (gain-scheduled)", "delayaware:smith=false", da))
    out.append(("DA no-smith, d_hat=0 (delay-blind)", "delayaware:smith=false", dict(g_hat=g_nom, d_hat=0)))
    out.append(("DA no-deadband", "delayaware:hi=0.0,lo=0.0", da))
    out.append(("DA no-bound (umax=1)", "delayaware:umax=1.0", da))
    out.append(("DA g_hat x0.7", "delayaware", dict(g_hat=0.7 * g_nom, d_hat=d)))
    out.append(("DA g_hat x2", "delayaware", dict(g_hat=2.0 * g_nom, d_hat=d)))
    out.append(("DA d_hat=d/2", "delayaware", dict(g_hat=g_nom, d_hat=d // 2)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/sim")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--delays", default="0,1,4,16")
    ap.add_argument("--E", type=int, default=16)
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--T", type=int, default=4096)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    if a.quick:
        a.seeds, a.steps, a.delays = 1, 900, "0,16"
    os.makedirs(a.out, exist_ok=True)
    shifts = (a.steps // 3, 2 * a.steps // 3)
    scenarios = {"shift": dict(shift_rho=0.0, drift=0.0), "partial": dict(shift_rho=0.7, drift=0.0),
                 "drift": dict(shift_rho=0.0, drift=4e-4)}
    scen_shifts = {"shift": shifts, "partial": shifts, "drift": ()}
    rows, t0 = [], time.time()
    delays = [int(x) for x in a.delays.split(",")]
    jobs = []
    for sc, seed, d in itertools.product(scenarios, range(a.seeds), delays):
        if a.quick and sc != "shift":
            continue
        for v in variants(1.0, d):
            jobs.append((sc, seed, d, v[0]))
    n = 0
    for sc, seed, d in itertools.product(scenarios, range(a.seeds), delays):
        if a.quick and sc != "shift":
            continue
        pl = lambda: sim.Plant(E=a.E, k=a.k, T=a.T, seed=seed, **scenarios[sc])
        p0 = pl()
        g = sim.estimate_gain(lambda b: p0.load(b[None], rng=np.random.default_rng(5), T=2 ** 16)[0], a.E)
        for label, spec, df in variants(g, d):
            r = sim.run(spec, pl(), d=d, steps=a.steps, shifts=scen_shifts[sc], defaults=df)
            segs = M.segment_summary(r["load"], r["bias"], r["bounds"])
            mv = M.maxvio(r["load"]).mean(-1)
            for i, s in enumerate(segs):
                rows.append(dict(scenario=sc, seed=seed, delay=d, variant=label, seg=i, g=g,
                                 mean_maxvio=float(mv.mean()), **s))
            n += 1
            with open(os.path.join(a.out, "seg.csv"), "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader(); w.writerows(rows)
        print(f"[{n}/{len(jobs)}] {sc} seed={seed} d={d} g={g:.2f} t={time.time()-t0:.0f}s", flush=True)
        if sc == "shift" and seed == 0:                       # keep full histories of a few runs for figures
            for label, spec, df in variants(g, d):
                if label in ("fixed u=0.001", "fixed u=0.01", "DA full (eta=.5)", "DA no-smith, d_hat=0 (delay-blind)"):
                    r = sim.run(spec, pl(), d=d, steps=a.steps, shifts=shifts, defaults=df)
                    np.savez_compressed(os.path.join(a.out, f"hist_d{d}_{label.replace(' ', '_').replace('/', '')}.npz"),
                                        load=r["load"].astype(np.float32), bias=r["bias"].astype(np.float32))
    print("done ->", a.out)


if __name__ == "__main__":
    main()
