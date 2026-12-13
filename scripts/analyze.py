#!/usr/bin/env python3
"""Tables + figures from the simulator sweep and/or training runs. CPU only.

  python scripts/analyze.py --sim results/sim --out results/figs
  python scripts/analyze.py --runs results/main --out results/figs [--bridge]
Writes <out>/tables.md and PNGs. Never invents numbers: everything is aggregated from the CSV/NPZ files it is given.
"""
import argparse, glob, json, math, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from moe_lb import bridge as BR, metrics as M

COL = {"fixed": "#d55e00", "DA": "#0072b2", "other": "#7f7f7f", "aux": "#009e73", "decay": "#cc79a7"}


def fam(v):
    return "fixed" if v.startswith("fixed u") else "DA" if v.startswith("DA") else "decay" if "decay" in v else "other"


def md(df, fmt="{:.3f}"):
    return df.to_markdown(floatfmt=".3f") if hasattr(df, "to_markdown") else df.to_string()


def sim_report(d, out, tables):
    df = pd.read_csv(os.path.join(d, "seg.csv"))
    post = df[(df.seg > 0) | (df.scenario == 'drift')].copy()   # drift runs have a single segment
    post["never"] = post.settle.isna()
    g = post.groupby(["scenario", "delay", "variant"]).agg(
        settle=("settle", "median"), never=("never", "mean"), ss_rms=("ss_rms_r", "mean"), ss_maxvio=("ss_maxvio", "mean"),
        jitter=("jitter", "mean"), flip=("flip", "mean"), n=("seed", "nunique")).reset_index()
    for sc in g.scenario.unique():
        for dl in sorted(g.delay.unique()):
            t = g[(g.scenario == sc) & (g.delay == dl)].drop(columns=["scenario", "delay"]).set_index("variant")
            tables.append(f"### Simulator: scenario={sc}, delay d={dl} (post-shift segments; settle = median steps to MaxVio<=0.25, "
                          f"never = share of runs that never settle)\n\n" + t.round(4).to_markdown() + "\n")
    # Pareto plots (settle vs steady-state error), one panel per delay, scenario 'shift'
    sh = g[g.scenario == "shift"]
    delays = sorted(sh.delay.unique())
    fig, axs = plt.subplots(1, len(delays), figsize=(3.6 * len(delays), 3.4), sharey=True)
    axs = np.atleast_1d(axs)
    for ax, dl in zip(axs, delays):
        t = sh[sh.delay == dl]
        xmax = np.nanmax(t.settle) * 3 if t.settle.notna().any() else 1000
        for _, r in t.iterrows():
            x = r.settle if not (pd.isna(r.settle) or r.never > 0.5) else xmax
            f = fam(r.variant)
            ax.scatter(x, r.ss_rms, c=COL[f], marker="x" if r.never > 0.5 else "o", s=28, alpha=.85)
        fx = t[t.variant.str.startswith("fixed u")].sort_values("variant")
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_title(f"delay d={dl}"); ax.set_xlabel("steps to settle after shift (x = never)")
        ax.grid(alpha=.2)
    axs[0].set_ylabel("steady-state RMS relative load error")
    axs[-1].scatter([], [], c=COL["fixed"], label="fixed-rate (u sweep)"); axs[-1].scatter([], [], c=COL["DA"], label="delay-aware variants")
    axs[-1].scatter([], [], c=COL["decay"], label="u0/(1+n/tau)"); axs[-1].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(out, "sim_pareto.png"), dpi=200); plt.close(fig)
    # limit-cycle collapse: excess RMS of fixed-rate vs u*g*(2d+1)
    fx = post[(post.variant.str.startswith("fixed u")) & (post.scenario == "shift")].copy()
    fx["u"] = fx.variant.str.extract(r"u=([0-9.e-]+)").astype(float)
    E, T, k = 16, 4096, 2
    floor = math.sqrt((E - 1) / (T * k))
    fx["amp"] = fx.u * fx.g * (2 * fx.delay + 1)
    fx["excess"] = np.sqrt(np.maximum(fx.ss_rms_r ** 2 - floor ** 2, 0))
    fx = fx[fx.amp >= 0.05]          # left branch = too slow to converge inside the segment (not oscillation)
    fig, ax = plt.subplots(figsize=(4.4, 3.4))
    for dl, c in zip(sorted(fx.delay.unique()), ["#0072b2", "#009e73", "#e69f00", "#d55e00"]):
        s = fx[fx.delay == dl].groupby("amp").excess.mean()
        ax.plot(s.index, s.values, "o-", c=c, label=f"d={dl}", ms=4)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("u g (2d+1): noise-free cycle peak-to-peak", fontsize=8)
    ax.set_ylabel("excess RMS load error", fontsize=8); ax.legend(fontsize=7); ax.grid(alpha=.2)
    fig.tight_layout(); fig.savefig(os.path.join(out, "sim_limit_cycle_collapse.png"), dpi=200); plt.close(fig)
    tables.append(f"Sampling-noise floor sqrt((E-1)/(T*k)) = {floor:.4f} (E={E}, T={T}, k={k}).\n")
    # timeseries
    fs = sorted(glob.glob(os.path.join(d, "hist_d16_*.npz")))
    if fs:
        fig, ax = plt.subplots(figsize=(6, 3.2))
        for f in fs:
            h = np.load(f)
            mv = M.maxvio(h["load"]).mean(-1)
            lab = os.path.basename(f)[8:-4].replace("_", " ")
            ax.plot(np.convolve(mv, np.ones(5) / 5, "valid"), lw=1, label=lab)
        ax.set_xlabel("step"); ax.set_ylabel("MaxVio (5-step avg)"); ax.set_title("d=16, two shifts"); ax.legend(fontsize=6); ax.grid(alpha=.2)
        fig.tight_layout(); fig.savefig(os.path.join(out, "sim_timeseries_d16.png"), dpi=200); plt.close(fig)


def runs_report(d, out, tables, bridge):
    rows = [json.load(open(p)) | {"dir": os.path.dirname(p)} for p in sorted(glob.glob(os.path.join(d, "*", "summary.json")))]
    if not rows:
        tables.append("(no runs found)\n"); return
    df = pd.DataFrame(rows)
    # step time: use the MEDIAN of steps.csv (skip first 20 steps); the summary.json mean is inflated by a few slow steps
    med = []
    for dd in df.dir:
        st = pd.read_csv(os.path.join(dd, "steps.csv")).step_ms.values
        med.append(float(np.median(st[20:] if len(st) > 40 else st)))
    df["step_ms"] = med
    df["tokens_per_s"] = df.tokens / df.steps / (df.step_ms / 1e3)
    keys = ["ctrl", "delay", "schedule"]
    agg = df.groupby(keys).agg(n=("seed", "count"), fw_ppl=("final_fw_ppl", "mean"), fw_ppl_sd=("final_fw_ppl", "std"),
                               wiki_ppl=("final_wiki_ppl", "mean"), wiki_ppl_sd=("final_wiki_ppl", "std"),
                               maxvio=("mean_maxvio", "mean"), tail_maxvio=("tail_maxvio", "mean"), cv=("mean_cv", "mean"),
                               drop_at_c=("mean_drop", "mean"), flip=("flip", "mean"), jitter=("jitter", "mean"),
                               ms_step=("step_ms", "mean"), tok_s=("tokens_per_s", "mean")).reset_index()
    tables.append("### Training runs (equal tokens; mean over seeds; sd = across seeds)\n\n" + agg.round(4).to_markdown(index=False) + "\n")
    agg.to_csv(os.path.join(out, "runs_aggregate.csv"), index=False)
    # curves
    for sched in df.schedule.unique():
        fig, axs = plt.subplots(1, 2, figsize=(8, 3.2))
        for (ctrl, dl), g in df[df.schedule == sched].groupby(["ctrl", "delay"]):
            mvs, ppl = [], []
            for dd in g.dir:
                h = np.load(os.path.join(dd, "hist.npz"))
                mvs.append(M.maxvio(h["load"]).mean(-1))
                ev = pd.read_csv(os.path.join(dd, "evals.csv")); ppl.append(ev.wiki_ppl.values)
            n = min(map(len, mvs)); mv = np.mean([m[:n] for m in mvs], 0)
            lab = f"{ctrl} d={dl}"
            axs[0].plot(np.convolve(mv, np.ones(10) / 10, "valid"), lw=1, label=lab)
            m = min(map(len, ppl)); axs[1].plot(ev.tokens.values[:m] / 1e6, np.mean([p[:m] for p in ppl], 0), lw=1, label=lab)
        axs[0].set_xlabel("step"); axs[0].set_ylabel("MaxVio (mean over layers)"); axs[1].set_xlabel("train tokens (M)")
        axs[1].set_ylabel("WikiText-103 val PPL (GPT-2 tokens)"); axs[1].set_yscale("log"); axs[0].legend(fontsize=5)
        for a_ in axs: a_.grid(alpha=.2)
        fig.suptitle(f"schedule {sched}", fontsize=8); fig.tight_layout()
        fig.savefig(os.path.join(out, f"runs_curves_{sched.replace(':', '').replace(',', '-')}.png"), dpi=200); plt.close(fig)
    # tokens to target PPL (within each schedule, target = worst final group-mean wiki PPL * 1.0)
    tt = []
    for sched, gs in df.groupby("schedule"):
        tgt = gs.groupby(["ctrl", "delay"]).final_wiki_ppl.mean().max()
        for (ctrl, dl), g in gs.groupby(["ctrl", "delay"]):
            vals = []
            for dd in g.dir:
                ev = pd.read_csv(os.path.join(dd, "evals.csv"))
                hit = ev[ev.wiki_ppl <= tgt]
                vals.append(hit.tokens.iloc[0] if len(hit) else np.nan)
            tt.append(dict(schedule=sched, ctrl=ctrl, delay=dl, target_wiki_ppl=tgt, tokens_to_target=np.nanmean(vals)))
    if tt:
        tables.append("### Tokens to target WikiText PPL (target = worst final group-mean PPL in the schedule; eval granularity limits resolution)\n\n"
                      + pd.DataFrame(tt).round(1).to_markdown(index=False) + "\n")
    if bridge:
        out_rows = []
        for r in rows:
            p = os.path.join(r["dir"], "trace_wiki_val.npz")
            if not os.path.exists(p):
                continue
            t = np.load(p); ids, E = t["ids"].astype(int), int(t["E"])
            loc = BR.locality(ids, E)
            for S in sorted({max(2, E // 4), E // 2, 3 * E // 4}):
                out_rows.append(dict(ctrl=r["ctrl"], delay=r["delay"], schedule=r["schedule"], seed=r["seed"], slots=S, E=E,
                                     lru_miss=BR.miss_rate(ids, E, S, "lru"), lfu_miss=BR.miss_rate(ids, E, S, "lfu"),
                                     wiki_ppl=r["final_wiki_ppl"], **loc))
        if out_rows:
            b = pd.DataFrame(out_rows); b.to_csv(os.path.join(out, "bridge.csv"), index=False)
            bt = b.groupby(["ctrl", "delay", "schedule", "slots"]).agg(wiki_ppl=("wiki_ppl", "mean"), lru_miss=("lru_miss", "mean"),
                                                                       lfu_miss=("lfu_miss", "mean"), reuse_prev=("reuse_prev", "mean"),
                                                                       distinct_w16=("distinct_w16", "mean"), usage_cv=("usage_cv", "mean")).reset_index()
            tables.append("### Serving bridge: batch-1 decode replay of held-out WikiText routing (per-layer slot cache)\n\n" + bt.round(4).to_markdown(index=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim"); ap.add_argument("--runs"); ap.add_argument("--out", default="results/figs")
    ap.add_argument("--bridge", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    tables = []
    if a.sim:
        sim_report(a.sim, a.out, tables)
    if a.runs:
        runs_report(a.runs, a.out, tables, a.bridge)
    open(os.path.join(a.out, "tables.md"), "w").write("\n".join(tables))
    print("wrote", os.path.join(a.out, "tables.md"))


if __name__ == "__main__":
    main()
