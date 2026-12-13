#!/usr/bin/env python3
"""CPU-only (~1-2 min): sign rule vs linear integral (PID(I)) vs ID Balancing vs the delay-aware controller under delay d,
on the simulator plant (moe_lb/sim.py). Answers: does the linear rule go unstable above K = 2 sin(pi/(2(2d+1))), and does the sign
rule's bounded limit cycle make it safer at large delay?   (Simulated plant, NOT real training.)

  python scripts/simulate_pid.py --out results/sim_pid
Writes results/sim_pid/pid_sim.csv and prints a table (steady-state MaxVio, settle steps after the 2 shifts, median over seeds).
"""
import argparse
import csv
import itertools
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from moe_lb import controllers as C, metrics as M, sim


def variants(g, d):
    da = dict(g_hat=g, d_hat=d)
    out = [("fixed sign u=1e-3", "fixed:u=0.001", {}), ("fixed sign u=3e-3", "fixed:u=0.003", {})]
    for k in (3e-4, 1e-3, 3e-3, 1e-2):
        K = k * g                                                       # loop gain of the linear rule
        out.append((f"PID(I) k={k:g} (K={K:.3f}, kmax={C.kmax(d):.3f})", f"pidi:k={k}", {}))
    for ki in (1e-3, 3e-3, 6e-3):
        out.append((f"ID ki=kd={ki:g}", f"idbal:ki={ki},kd={ki}", {}))
    out.append(("delay-aware umax=1e-3", "delayaware:umax=0.001", da))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/sim_pid")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--delays", default="0,1,4,16")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    shifts = (a.steps // 3, 2 * a.steps // 3)
    rows = []
    for seed, d in itertools.product(range(a.seeds), [int(x) for x in a.delays.split(",")]):
        mk = lambda: sim.Plant(E=16, k=2, T=4096, seed=seed, shift_rho=0.0)
        p0 = mk()
        g = sim.estimate_gain(lambda b: p0.load(b[None], rng=np.random.default_rng(5), T=2 ** 16)[0], 16)
        for label, spec, df in variants(g, d):
            r = sim.run(spec, mk(), d=d, steps=a.steps, shifts=shifts, defaults=df)
            segs = M.segment_summary(r["load"], r["bias"], r["bounds"])
            for i, s in enumerate(segs):
                rows.append(dict(seed=seed, delay=d, g=g, variant=label.split(" (")[0] if label.startswith("PID") else label,
                                 full=label, seg=i, ss_maxvio=s["ss_maxvio"], settle=s["settle"] if s["settle"] is not None else np.nan,
                                 jitter=s["jitter"], peak=s["peak_maxvio"]))
    with open(os.path.join(a.out, "pid_sim.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    import pandas as pd
    df = pd.DataFrame(rows)
    df["variant"] = df["full"].str.replace(r"\(K=.*\)", "", regex=True).str.strip()
    t = df.groupby(["delay", "full"]).agg(ss_maxvio=("ss_maxvio", "median"), settle=("settle", "median"),
                                          jitter=("jitter", "median"), g=("g", "mean")).round(3)
    print(t.to_string())
    print("\nK = k*g is the linear loop gain; stable iff K < kmax(d) = 2 sin(pi/(2(2d+1))). Sign rule has no such bound but a limit "
          "cycle of amplitude u*g*(2d+1).")


if __name__ == "__main__":
    main()
