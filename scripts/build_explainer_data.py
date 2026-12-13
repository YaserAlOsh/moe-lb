#!/usr/bin/env python3
"""Collect every number the explainer site (docs/explainer/) shows into docs/explainer/data.js.

Re-run after new results:  python scripts/build_explainer_data.py
Sources: results/main (E=16, single GPU, simulated delay), results/tune (E=16 seed-10 screening),
results/e64 (E=64), results/h200_2node (2-node H200; falls back to the table pasted from the cluster on 2026-11-26).
"""
import glob, json, os
import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
R = lambda *p: os.path.join(ROOT, *p)
OUT = R("docs", "explainer", "data.js")


def load(folder):
    rows = [json.load(open(p)) for p in glob.glob(R(folder, "*", "summary.json"))]
    return pd.DataFrame(rows)


def rnd(x, n=4):
    if isinstance(x, float):
        return None if np.isnan(x) else round(x, n)
    return x


def runs(df, cols=("ctrl", "delay", "seed", "tail_maxvio", "final_fw_ppl", "final_wiki_ppl", "mean_drop")):
    return [{c: rnd(r[c]) if not isinstance(r[c], (np.integer,)) else int(r[c]) for c in cols} for _, r in df.iterrows()]


def mv_trace(path, smooth=50, every=10):
    s = pd.read_csv(path)
    mv = s["maxvio"].rolling(smooth, min_periods=1).mean().to_numpy()
    idx = np.arange(0, len(mv), every)
    return [[int(i), round(float(mv[i]), 4)] for i in idx]


D = {}
main = load("results/main")
main = main[main.seed.isin([0, 1, 2])]
fw = main[main.schedule == "fw"]
D["e16_fw"] = runs(fw)
D["e16_shift"] = runs(main[main.schedule != "fw"], cols=("ctrl", "delay", "seed", "tail_maxvio", "final_fw_ppl",
                                                          "final_wiki_ppl", "mean_drop", "settle_after_shift"))
for r in D["e16_shift"]:
    r["settle_after_shift"] = json.loads(r["settle_after_shift"])
D["e16_meta"] = dict(params_total=int(fw.params_total.iloc[0]), params_active=int(fw.params_active.iloc[0]),
                     steps=int(fw.steps.iloc[0]), tokens=int(fw.tokens.iloc[0]))

# seed-10 screening (E=16): fixed / delay-aware in results/tune, PID comparators in results/main
tune = pd.concat([load("results/tune"), load("results/main")])
tune = tune[(tune.seed == 10) & (tune.schedule == "fw")].drop_duplicates("name")
D["e16_tune"] = runs(tune, cols=("ctrl", "delay", "tail_maxvio", "final_fw_ppl", "mean_drop"))

# training traces, E=16 seed 0 (MaxVio averaged over layers, 50-step moving average)
T = {}
for key, name in [("fixed_d0", "fixed_u0.001__d0__fw__s0"), ("fixed_d16", "fixed_u0.001__d16__fw__s0"),
                  ("da_d16", "delayaware_umax0.001__d16__fw__s0"), ("idbal_d16", "idbal_ki0.001_kd0.001__d16__fw__s0")]:
    T[key] = mv_trace(R("results/main", name, "steps.csv"))
for key, name in [("fixed_d16", "fixed_u0.001__d16__fw0.4-wiki0.3-fw0.3__s0"),
                  ("da_d16", "delayaware_umax0.001__d16__fw0.4-wiki0.3-fw0.3__s0"),
                  ("idbal_d16", "idbal_ki0.001_kd0.001__d16__fw0.4-wiki0.3-fw0.3__s0")]:
    T["shift_" + key] = mv_trace(R("results/main", name, "steps.csv"))
D["traces"] = T

# one expert's bias and load, steps 2000-2300: the oscillation under delay
H = {k: np.load(R("results/main", n, "hist.npz")) for k, n in
     [("fixed_d0", "fixed_u0.001__d0__fw__s0"), ("fixed_d16", "fixed_u0.001__d16__fw__s0"),
      ("da_d16", "delayaware_umax0.001__d16__fw__s0"), ("idbal_d16", "idbal_ki0.001_kd0.001__d16__fw__s0")]}
w = slice(2000, 2300)
b = H["fixed_d16"]["bias"][w]
L, E = b.shape[1:]
l, e = np.unravel_index(np.argmax(b.max(0) - b.min(0)), (L, E))
D["expert_trace"] = dict(layer=int(l), expert=int(e), start=2000, series={
    k: dict(bias=[round(float(v), 5) for v in h["bias"][w, l, e] - h["bias"][w, l].mean(-1)],
            load=[round(float(v), 4) for v in E * h["load"][w, l, e] - 1])
    for k, h in H.items()})
# imbalance split into fluctuation (per-expert std over time) and lasting offset (|per-expert mean|), last 20% of steps,
# averaged over all 96 expert loops (6 layers x 16 experts), seed 0
D["fluct"] = {}
for k, h in H.items():
    r = E * h["load"][-610:] - 1
    D["fluct"][k] = dict(sd=round(float(r.std(0).mean()), 4), offset=round(float(np.abs(r.mean(0)).mean()), 4),
                         maxvio=round(float(r.max(-1).mean()), 4))
# a snapshot of all 16 expert loads (layer l): early (step 30) vs final step, fixed d=0
h = H["fixed_d0"]["load"]
D["load_snapshot"] = dict(layer=int(l), early=[round(float(v), 4) for v in E * h[30, l] - 1],
                          late=[round(float(v), 4) for v in E * h[-1, l] - 1])

# E=64
e64 = load("results/e64")
D["e64_tune"] = runs(e64[e64.seed == 10], cols=("ctrl", "delay", "tail_maxvio", "final_fw_ppl", "mean_drop"))
D["e64_main"] = runs(e64[e64.seed.isin([0, 1, 2])])
D["e64_meta"] = dict(params_total=int(e64.params_total.iloc[0]), params_active=int(e64.params_active.iloc[0]),
                     step_ms_h200=round(float(e64.step_ms.median()), 1))

# Oscillation analysis (why delay matters less at E=64): per-expert load error r over the last 20% of steps, split into
# fast noise (step-to-step) and slow swings (10-step moving average), mean over 6 layers x E experts and seeds 0-2.
def osc_stats(path):
    L = np.load(os.path.join(path, "hist.npz"))["load"][-610:]
    r = L.shape[-1] * L - 1
    k = 10
    slow = np.apply_along_axis(lambda x: np.convolve(x, np.ones(k) / k, mode="valid"), 0, r)
    return dict(maxvio=float(r.max(-1).mean()), slow=float(slow.std(0).mean()), fast=float((r[k - 1:] - slow).std(0).mean()))


def g_median(paths):
    g = [np.load(os.path.join(p, "hist.npz"))["g"] for p in paths]
    return float(np.median(np.concatenate([x[len(x) // 5:] for x in g])))


O = []
for E, base, suf in ((16, "results/main", ""), (64, "results/e64", "__E64k8f128")):
    da16 = [R(base, f"delayaware_umax0.001__d16__fw{suf}__s{s}") for s in range(3)]
    gE = g_median(da16)
    for ctrl in ("fixed_u0.001", "delayaware_umax0.001"):
        row = dict(E=E, ctrl=ctrl, g=round(gE, 2))
        for d in (0, 16):
            S = [osc_stats(R(base, f"{ctrl}__d{d}__fw{suf}__s{s}")) for s in range(3)]
            for kk in S[0]:
                row[f"{kk}_d{d}"] = round(float(np.mean([x[kk] for x in S])), 4)
        if ctrl.startswith("fixed"):   # sign-rule limit cycle: peak-to-peak u*g*(2d+1), triangle wave sd = (p2p/2)/sqrt(3)
            row["added_slow_obs"] = round(float(np.sqrt(max(row["slow_d16"] ** 2 - row["slow_d0"] ** 2, 0))), 4)
            row["added_slow_pred"] = round(1e-3 * gE * 33 / 2 / np.sqrt(3), 4)
        O.append(row)
D["oscillation"] = O

# H200 2 nodes
p = R("results/h200_2node", "h200_summary.csv")
if os.path.exists(p):
    h2 = pd.read_csv(p)
    h2 = h2[h2.steps == h2.steps.max()]
    D["h200"] = runs(h2, cols=("ctrl", "telemetry", "seed", "d_hat", "tail_maxvio", "final_fw_ppl", "mean_drop",
                               "staleness_median", "staleness_p95", "step_ms", "comm_ms_median"))
    D["h200_source"] = "results/h200_2node/h200_summary.csv"
else:   # means over 3 seeds, copied from the cluster output (h200_summarize.py, 2026-11-26)
    cols = ["ctrl", "telemetry", "d_hat", "n", "fw_ppl", "tail_maxvio", "drop_pct", "stale_med", "stale_p95", "comm_ms",
            "step_ms"]
    rows = [["delayaware:umax=0.001", "sync", 0, 3, 147.047, 0.1471, 6.06, 0, 0, 0, 65.38],
            ["fixed:u=0.001", "sync", 0, 3, 145.854, 0.1486, 5.99, 0, 0, 0, 65.19],
            ["delayaware:umax=0.001", "async", 8, 3, 145.487, 0.1587, 6.79, 8, 8, 491.7, 62.84],
            ["fixed:u=0.001", "async", 0, 3, 146.339, 0.1871, 6.96, 8, 8, 502.5, 64.00],
            ["delayaware:umax=0.001", "sampled", 0, 3, 146.642, 0.2126, 7.03, 7, 15, None, 63.12],
            ["delayaware:umax=0.001", "sampled", 8, 3, 143.705, 0.1987, 7.10, 7, 15, None, 63.38],
            ["fixed:u=0.001", "sampled", 0, 3, 148.433, 0.2377, 7.15, 7, 15, None, 62.33],
            ["fixed:u=0.0003", "sampled", 0, 3, 147.928, 0.2582, 15.00, 7, 15, None, 63.58]]
    D["h200_means"] = [dict(zip(cols, r)) for r in rows]
    D["h200_source"] = "cluster output pasted 2026-11-26 (results/h200_2node not copied to this PC)"

# local 5070 Ti throughput measurements (scripts/throughput.py, 2026-12-01)
D["throughput"] = [dict(cfg="E=16, top-2, d_ff 512", total=79.5, active=30.0, ms=108.8),
                   dict(cfg="E=64, top-8, d_ff 128", total=79.6, active=30.1, ms=423.2),
                   dict(cfg="E=64, top-2, d_ff 128", total=79.6, active=24.8, ms=243.5)]

os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w", encoding="utf-8") as f:
    f.write("// generated by scripts/build_explainer_data.py - do not edit by hand\nwindow.DATA = ")
    json.dump(D, f, separators=(",", ":"))
    f.write(";\n")
print(f"wrote {OUT} ({os.path.getsize(OUT)/1024:.0f} KB); keys: {list(D)}")
