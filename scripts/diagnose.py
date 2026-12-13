#!/usr/bin/env python3
"""Diagnose why a controller chatters: compares measured load noise with the simulator's assumption.
  python scripts\\diagnose.py results\\main\\delayaware__d4__fw__s0 results\\main\\fixed_u0.001__d4__fw__s0 results\\main\\aux_alpha0.01__d0__fw__s0
Prints per run (steps >= 500 only): rms relative load error, lag-1 / lag-4 autocorrelation of r, share of steps with |r|>0.08
(the default deadband), mean |bias increment|, share of increments at the 5e-3 bound, bias RMS, and the probed gain g_hat.
Independent sampling noise would give rms ~ sqrt((E-1)/(N k)) (N = tokens/step = 8192, k = 2) = 0.030 and autocorr ~ 0."""
import os, sys
import numpy as np

for d in sys.argv[1:]:
    h = np.load(os.path.join(d, "hist.npz"))
    L, E = h["load"].shape[1:]
    T0 = min(500, h["load"].shape[0] // 3)
    r = E * h["load"][T0:] - 1.0
    db = np.diff(h["bias"][T0 - 1:], axis=0)
    def ac(x, lag):
        x = x - x.mean(0); return float((x[lag:] * x[:-lag]).mean() / (x * x).mean())
    floor = np.sqrt((E - 1) / (8192 * 2))
    g = h["g"]
    print(f"{os.path.basename(d)}\n  rms r={np.sqrt((r**2).mean()):.3f} (independent-noise floor {floor:.3f})  "
          f"autocorr lag1={ac(r,1):.2f} lag4={ac(r,4):.2f}  |r|>0.08: {(np.abs(r)>0.08).mean():.2f}\n"
          f"  mean|dBias|={np.abs(db).mean():.5f}  at-bound(>=4.5e-3): {(np.abs(db)>=4.5e-3).mean():.3f}  "
          f"bias rms={np.sqrt((h['bias'][-1]**2).mean()):.3f}  g_hat mean={g.mean() if g.size else float('nan'):.1f} "
          f"(min {g.min() if g.size else float('nan'):.1f}, max {g.max() if g.size else float('nan'):.1f})")