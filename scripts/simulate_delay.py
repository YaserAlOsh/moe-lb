#!/usr/bin/env python3
"""CPU-only (~1-3 min): do the controllers still work when the delay is NOT constant?   (Simulated plant, NOT training.)

Delay models (moe_lb/delay.py), all DRAWING lags with mean d (in-order delivery makes the realised age larger):
  fixed (original), jitter cv=0.5, jitter cv=1.0 (heavier spikes), loaddep (delay grows with the current imbalance).
Controllers at their tuned settings: fixed rate u=1e-3 (DeepSeek), delay-aware (assumes d_hat = mean d), ID Balancing.

  python scripts/simulate_delay.py --out results/jitter_sim
Writes delay_sim.csv (one row per run and segment) and delay_sim.md (medians over seeds and the 3 segments).
"""
import argparse, csv, itertools, os, sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from moe_lb import metrics as M, sim
from moe_lb.delay import DelayLine

MODES = [("fixed", "fixed", 0.5), ("jitter cv=0.5", "jitter", 0.5), ("jitter cv=1.0", "jitter", 1.0),
         ("load-dependent", "loaddep", 0.5)]


def controllers(g, d):
    return [("fixed rate u=1e-3", "fixed:u=0.001", {}),
            ("delay-aware (d_hat = mean d)", "delayaware:umax=0.001", dict(g_hat=g, d_hat=d)),
            ("ID Balancing ki=kd=1e-3", "idbal:ki=0.001,kd=0.001", {})]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/jitter_sim")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--delays", default="8,16")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    shifts = (a.steps // 3, 2 * a.steps // 3)
    rows = []
    for seed, d in itertools.product(range(a.seeds), [int(x) for x in a.delays.split(",")]):
        mk = lambda: sim.Plant(E=16, k=2, T=4096, seed=seed, shift_rho=0.0)
        p0 = mk()
        g = sim.estimate_gain(lambda b: p0.load(b[None], rng=np.random.default_rng(5), T=2 ** 16)[0], 16)
        for (mlabel, mode, cv), (clabel, spec, df) in itertools.product(MODES, controllers(g, d)):
            dl = DelayLine(d, mode, cv, seed)
            r = sim.run(spec, mk(), d=d, steps=a.steps, shifts=shifts, defaults=df, delay_line=dl)
            st = r["delay"]
            for i, s in enumerate(M.segment_summary(r["load"], r["bias"], r["bounds"])):
                rows.append(dict(seed=seed, delay=d, mode=mlabel, controller=clabel, seg=i, ss_maxvio=s["ss_maxvio"],
                                 settle=s["settle"] if s["settle"] is not None else np.nan, peak=s["peak_maxvio"],
                                 age_mean=st["age_mean"], age_p95=st["age_p95"], age_max=st["age_max"],
                                 discarded=st["n_discarded"]))
    with open(os.path.join(a.out, "delay_sim.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    import pandas as pd
    df = pd.DataFrame(rows)
    t = df.groupby(["delay", "mode", "controller"], sort=False).agg(
        ss_maxvio=("ss_maxvio", "median"), settle=("settle", "median"), never_settled=("settle", lambda s: int(s.isna().sum())),
        age_mean=("age_mean", "mean"), age_p95=("age_p95", "mean"), age_max=("age_max", "max")).round(3)
    piv = df.groupby(["delay", "mode", "controller"], sort=False).ss_maxvio.median().unstack("controller").round(3)
    md = ["# Variable-delay simulation (simulated plant, NOT real training)\n",
          f"{a.seeds} seeds x 3 segments (2 distribution shifts), {a.steps} steps. Median steady-state MaxVio "
          "(lower is better). Every delay model DRAWS lags with mean d, but delivery is in order (a late measurement "
          "holds back the ones behind it), so the REALISED mean age is larger: see age_mean below.\n",
          piv.to_markdown(), "\n## Detail\n",
          t.to_markdown()]
    open(os.path.join(a.out, "delay_sim.md"), "w").write("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
