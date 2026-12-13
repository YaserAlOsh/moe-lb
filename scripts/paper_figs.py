#!/usr/bin/env python3
"""Paper figures + paired-difference table from a results directory of training runs (CPU).
  python scripts/paper_figs.py --runs results/main --out results/figs
Outputs: fig_delay_sweep.png, fig_shift_response.png, fig_bias_zoom.png, fig_spectrum.png, paired.md, paper_numbers.json
Everything is computed from summary.json / hist.npz / evals.csv in the run directories; missing runs are skipped."""
import argparse, glob, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from moe_lb import metrics as M

NAME = {"aux:alpha=0.01": "aux loss", "fixed:u=0.001": "fixed u=1e-3", "fixed:u=0.0003": "fixed u=3e-4",
        "fixed:u=0.003": "fixed u=3e-3", "fixed:u=0.01": "fixed u=1e-2",
        "delayaware:umax=0.001": "delay-aware (bound 1e-3)", "delayaware": "delay-aware (bound 5e-3, first default)",
        "delayaware:umax=0.001,eta=0.25": "delay-aware (bound 1e-3, eta 0.25)"}
COL = {"aux loss": "#009e73", "fixed u=1e-3": "#d55e00", "fixed u=3e-4": "#e69f00", "delay-aware (bound 1e-3)": "#0072b2",
       "delay-aware (bound 5e-3, first default)": "#7f7f7f", "delay-aware (bound 1e-3, eta 0.25)": "#56b4e9",
       "fixed u=3e-3": "#cc79a7", "fixed u=1e-2": "#8c564b"}
PRIMARY = "delayaware:umax=0.001"


def load(runs):
    rows = []
    for p in sorted(glob.glob(os.path.join(runs, "*", "summary.json"))):
        r = json.load(open(p)); r["dir"] = os.path.dirname(p); r["label"] = NAME.get(r["ctrl"], r["ctrl"]); rows.append(r)
    return pd.DataFrame(rows)


def maxvio_curve(d, w=10):
    h = np.load(os.path.join(d, "hist.npz"))
    mv = M.maxvio(h["load"]).mean(-1)
    return np.convolve(mv, np.ones(w) / w, "valid"), h


def fig_delay_sweep(df, out):
    fw = df[df.schedule == "fw"]
    if fw.empty: return
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9))
    for lab, g in fw.groupby("label"):
        for ax, col in zip(axs, ("tail_maxvio", "final_fw_ppl")):
            m = g.groupby("delay")[col].agg(["mean", "std"])
            ax.errorbar(np.arange(len(m)) if False else m.index + 0.0, m["mean"], m["std"].fillna(0), marker="o", ms=4, lw=1,
                        capsize=2, label=lab, color=COL.get(lab))
    axs[0].set_ylabel("tail MaxVio (last 20% of steps)"); axs[1].set_ylabel("FineWeb-Edu val PPL (GPT-2 tokens)")
    for ax in axs:
        ax.set_xlabel("measurement delay d (steps)"); ax.set_xticks(sorted(fw.delay.unique())); ax.grid(alpha=.2)
    axs[1].legend(fontsize=5.5)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_delay_sweep.png"), dpi=220); plt.close(fig)


def fig_shift_response(df, out):
    sh = df[df.schedule != "fw"]
    if sh.empty: return
    delays = sorted(sh.delay.unique())
    fig, axs = plt.subplots(1, len(delays), figsize=(3.6 * len(delays), 2.8), sharey=True)
    axs = np.atleast_1d(axs)
    for ax, dl in zip(axs, delays):
        for lab, g in sh[sh.delay == dl].groupby("label"):
            cs = [maxvio_curve(d)[0] for d in g.dir]
            n = min(map(len, cs))
            ax.plot(np.mean([c[:n] for c in cs], 0), lw=0.9, label=lab, color=COL.get(lab))
        h = np.load(os.path.join(sh[sh.delay == dl].dir.iloc[0], "hist.npz"))
        for b in h["bounds"][1:-1]:
            ax.axvline(b, color="k", ls=":", lw=0.8)
        ax.set_title(f"delay d={dl}", fontsize=8); ax.set_xlabel("step"); ax.set_ylim(0, 1.5); ax.grid(alpha=.2)
    axs[0].set_ylabel("MaxVio (mean over layers)"); axs[-1].legend(fontsize=5.5)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_shift_response.png"), dpi=220); plt.close(fig)


def _runs(df, ctrl, delay, sched="fw"):
    return df[(df.ctrl == ctrl) & (df.delay == delay) & (df.schedule == sched)].sort_values("seed")


def fig_bias_zoom(df, out, delay=16, steps=(2000, 2400)):
    items = [("fixed:u=0.001", delay), (PRIMARY, delay), ("fixed:u=0.001", 0)]
    if any(_runs(df, c, d).empty for c, d in items): return
    fig, axs = plt.subplots(len(items), 1, figsize=(3.4, 3.0), sharex=True)
    for ax, (c, d) in zip(axs, items):
        h = np.load(os.path.join(_runs(df, c, d).dir.iloc[0], "hist.npz"))
        T = len(h["bias"]); lo = min(steps[0], max(0, T - (steps[1] - steps[0]))); hi = min(lo + (steps[1] - steps[0]), T)
        b = h["bias"][lo:hi]
        L, E = b.shape[1:]
        l, e = np.unravel_index(np.argmax(b.std(0)), (L, E))
        ax.plot(np.arange(lo, hi), b[:, l, e], lw=0.8, color=COL.get(NAME.get(c, c)))
        ax.set_ylabel("bias", fontsize=7); ax.tick_params(labelsize=6)
        ax.set_title(f"{NAME.get(c, c)}, d={d} (layer {l}, expert {e})", fontsize=6.5, pad=2)
    axs[-1].set_xlabel("step", fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_bias_zoom.png"), dpi=220); plt.close(fig)


def spectrum(bias):
    x = np.diff(bias[len(bias) // 2:], axis=0)
    x = (x - x.mean(0)) * np.hanning(len(x))[:, None, None]
    P = (np.abs(np.fft.rfft(x, axis=0)) ** 2).mean((1, 2))
    f = np.fft.rfftfreq(len(x))
    return 1 / f[1:], P[1:] / np.median(P[1:])


def fig_spectrum(df, out, delay=16):
    items = [("fixed:u=0.001", delay), (PRIMARY, delay), ("fixed:u=0.001", 0)]
    if any(_runs(df, c, d).empty for c, d in items): return
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    for c, d in items:
        sp = [spectrum(np.load(os.path.join(r, "hist.npz"))["bias"]) for r in _runs(df, c, d).dir]
        per = sp[0][0]
        ax.plot(per, np.mean([s[1] for s in sp], 0), lw=0.9, label=f"{NAME.get(c, c)}, d={d}", color=COL.get(NAME.get(c, c)),
                ls="-" if d == delay else "--")
    ax.axvline(2 * (2 * delay + 1), color="k", ls=":", lw=0.8)
    ax.text(2 * (2 * delay + 1) * 1.05, ax.get_ylim()[1] * 0.5, f"2(2d+1)={2*(2*delay+1)}", fontsize=6, rotation=90, va="top")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(3, 300)
    ax.set_xlabel("period (steps)", fontsize=7); ax.set_ylabel("power / median", fontsize=7); ax.tick_params(labelsize=6)
    ax.legend(fontsize=5.5, loc="lower left"); ax.grid(alpha=.2)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_spectrum.png"), dpi=220); plt.close(fig)


def paired(df, out):
    lines, nums = ["| schedule | delay | A minus | metric | per-seed differences | mean | A better in |", "|---|---|---|---|---|---|---|"], {}
    for sched in df.schedule.unique():
        for d in sorted(df.delay.unique()):
            a = _runs(df, PRIMARY, d, sched)
            for ref in ("aux:alpha=0.01", "fixed:u=0.001", "fixed:u=0.0003", "delayaware"):
                r = _runs(df, ref, d, sched)
                s = sorted(set(a.seed) & set(r.seed))
                if len(s) < 2: continue
                for col, nm in (("tail_maxvio", "tail MaxVio"), ("final_fw_ppl", "FW PPL"), ("final_wiki_ppl", "Wiki PPL")):
                    x = a.set_index("seed").loc[s, col].values - r.set_index("seed").loc[s, col].values
                    lines.append(f"| {sched} | {d} | {NAME.get(ref, ref)} | {nm} | {', '.join(f'{v:+.3f}' if col=='tail_maxvio' else f'{v:+.1f}' for v in x)} | "
                                 f"{x.mean():+.3f} | {(x < 0).sum()}/{len(x)} seeds |")
                    nums[f"{sched}|{d}|{ref}|{col}"] = [float(v) for v in x]
    open(os.path.join(out, "paired.md"), "w").write("\n".join(lines) + "\n")
    json.dump(nums, open(os.path.join(out, "paper_numbers.json"), "w"), indent=1)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--runs", required=True); ap.add_argument("--out", default="results/figs")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    df = load(a.runs)
    if df.empty: sys.exit("no runs found")
    for f in (fig_delay_sweep, fig_shift_response, fig_bias_zoom, fig_spectrum, paired):
        f(df, a.out)
    print("wrote figures + paired.md to", a.out)


if __name__ == "__main__":
    main()
