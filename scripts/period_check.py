#!/usr/bin/env python3
"""Does the fixed-rate bias really limit-cycle with period 2(2d+1) steps? (theory: docs/stability.md, item 1)
  python scripts\\period_check.py results\\main                 # all fixed-rate runs in a directory
  python scripts\\period_check.py results\\sim/hist_d16_*.npz    # or explicit hist files (simulator format works too)
For each run: power spectrum of the per-expert bias INCREMENTS (+-u sign sequence) over the second half of training, averaged over layers and
experts; reports the dominant period and the predicted 2(2d+1). Real routing noise is not white (see diagnose.py), so a
clear peak is evidence for the theory and no peak is reported as such, not forced."""
import glob, json, os, sys
import numpy as np


def peak(bias, lo=3, hi=150):
    x = np.diff(bias[len(bias) // 2:], axis=0)        # increments: the +-u sign sequence; removes slow shift-induced drift
    x = x - x.mean(0)
    w = np.hanning(len(x))[:, None, None]
    P = (np.abs(np.fft.rfft(x * w, axis=0)) ** 2).mean((1, 2))
    f = np.fft.rfftfreq(len(x))
    per = 1 / np.maximum(f[1:], 1e-9)
    ok = (per >= lo) & (per <= hi)
    i = np.argmax(np.where(ok, P[1:], 0))
    prom = P[1:][i] / np.median(P[1:][ok])
    return per[i], prom


def main(args):
    items = []
    for a in args:
        if os.path.isdir(a):
            for d in sorted(glob.glob(os.path.join(a, "fixed*", "hist.npz"))):
                sj = json.load(open(os.path.join(os.path.dirname(d), "summary.json")))
                items.append((os.path.basename(os.path.dirname(d)), d, int(sj["delay"])))
        else:
            for f in glob.glob(a):
                dd = int(os.path.basename(f).split("_d")[1].split("_")[0])
                items.append((os.path.basename(f), f, dd))
    print(f"{'run':55s} {'delay':>5s} {'pred 2(2d+1)':>12s} {'peak period':>11s} {'prominence':>10s}")
    for name, f, d in items:
        h = np.load(f)
        per, prom = peak(h["bias"])
        print(f"{name:55s} {d:5d} {2*(2*d+1):12d} {per:11.1f} {prom:10.1f}")


if __name__ == "__main__":
    main(sys.argv[1:])