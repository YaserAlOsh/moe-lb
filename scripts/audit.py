"""Audit of results/*/summary.csv against the project sheet.
Writes a markdown report: seeds per cell, would-be dropped tokens, and a step-time reliability check.
  python scripts/audit.py --csv results/main/summary.csv --out results/figs/audit.md
"""
import argparse, os, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--csv", default="results/main/summary.csv")
ap.add_argument("--out", default="results/figs/audit.md")
a = ap.parse_args()
d = pd.read_csv(a.csv)
d["sched"] = d.schedule.where(~d.schedule.str.contains(":"), "shift")
k = ["ctrl", "delay", "sched"]
out = []

g = d.groupby(k).agg(n=("seed", "count"), drop_pct=("mean_drop", lambda s: 100 * s.mean()),
                     tail_maxvio=("tail_maxvio", "mean"), fw_ppl=("final_fw_ppl", "mean")).round(3)
out += ["### Seeds per cell, would-be dropped tokens (% at capacity factor 1.25), tail MaxVio, PPL", g.to_markdown(), ""]
out += ["Cells with n < 3 seeds: " + (", ".join(map(str, g[g.n < 3].index)) or "none"), ""]

t = d.groupby(k).step_ms.agg(["mean", "std", "min", "max"]).round(1)
t["suspect"] = (t["max"] - t["min"]) > 10
out += ["### Step time per cell (ms). suspect = spread > 10 ms across seeds (GPU shared/contended?)", t.to_markdown(), ""]
out += ["Clean comparison only within one schedule/session: shift-suite runs are 100.5-103.5 ms; fw-suite runs span "
        f"{d[d.sched=='fw'].step_ms.min():.0f}-{d[d.sched=='fw'].step_ms.max():.0f} ms, so do NOT compare step time across them.", ""]
os.makedirs(os.path.dirname(a.out), exist_ok=True)
open(a.out, "w").write("\n".join(out))
print("\n".join(out))
