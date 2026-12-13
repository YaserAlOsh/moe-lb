#!/usr/bin/env python3
"""Run a named suite of training runs at EQUAL token budget. Resumable (skips runs whose summary.json exists) and writes
results/<out>/summary.csv after every run.

  python scripts/bench.py --suite mvp --tokens 25e6 --dry-run --ms-per-step 150     # list runs + time estimate
  python scripts/bench.py --suite mvp --tokens 25e6 --out results/main
Suites (seeds 0..S-1):
  smoke  : 1 tiny CPU/GPU run per controller on synthetic data (5 min check of the whole pipeline)
  mvp    : aux-loss baseline, fixed-rate bias (DeepSeek), delay-aware, all at d=0, no shift
  delay  : d in {4,16}: fixed u=1e-3, fixed u=3e-4 (retuned rate), delay-aware (+Smith), delay-aware gain-scheduled only
  shift  : fw -> wiki -> fw shift at d=0 and d=16: aux (d=0 only), fixed u=1e-3, fixed u=3e-4 (retuned), delay-aware
  final  : delay-aware primary (umax=1e-3) and eta=0.25 ablation, d in {0,4,16}, seeds 0-2
  rate   : screening (seed 0): fixed u in {3e-4,3e-3,1e-2}; delay-aware eta {0.25,0.9}, umax=0.02 (looser bound), no deadband; d=4
  pidtune: seed 10, d in {0,16}: PID(I) k and ID Balancing gains (comparators from arXiv 2611.09252 / 2609.39137), 12 runs
  pid    : comparators at the gains set in PIDI / IDBAL above, fw, d in {0,4,16}, seeds 0..S-1 (18 runs)
  pidshift: same, fw->wiki->fw shift, d in {0,16} (12 runs)
  tune   : seed 10 (not a reporting seed), d in {0,16}: fixed u in {3e-4,1e-3} vs delay-aware strength variants (eta, bound, deadband)
  tune64 : E=64 (run with --n-expert 64 --top-k 8 --d-ff 128), seed 10, fw, d in {0,16}: equal screening for every controller
  main64 : E=64, seeds 0..S-1, fw, d in {0,16}: aux (d=0), fixed 1e-3 (DeepSeek default), FIX64, DA64, PIDI64, IDBAL64
  trace  : (add --trace-tokens N) record routing traces of every run for the serving bridge
  jitter16: VARIABLE delay with mean d=16 (moe_lb/delay.py): jitter (cv 0.5) and load-dependent, fixed 1e-3 / DA / IDBAL,
           seeds 0..S-1 (18 runs, ~1.6 h on the 5070 Ti). Constant-d=16 baselines are the existing delay/pid runs in results/main.
"""
import argparse, csv, dataclasses, glob, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from moe_lb.train import Args, run

SHIFT = "fw:0.4,wiki:0.3,fw:0.3"
DA = "delayaware:umax=0.001"      # primary delay-aware setting, chosen on seed 10 (suite tune), NOT on reporting seeds 0-2
PIDI = "pidi:k=0.003"             # chosen on seed 10 (suite pidtune): best tail MaxVio AND fw PPL at d=16 (0.158 / 146.4)
IDBAL = "idbal:ki=0.001,kd=0.001"
# E=64 (fine-grained: 64 experts, top-8, d_ff=128 -> same total/active params and token-slots per expert as E=16).
# Chosen on seed 10 (suite tune64, results/e64), same rule as pidtune: best tail MaxVio AND fw PPL at d=16
# (d=16 tail MaxVio / PPL): fixed 1e-3 0.265/134.8 > 3e-4 0.294/139.1; DA umax 1e-3 0.254/137.7 vs 3e-4 0.306/136.9
# (tail clearly better, PPL within 1 -> keep the pre-specified primary); pidi 1e-3 0.275/134.9 > 3e-3 0.277/137.6;
# idbal 3e-3 0.254/137.0 > 1e-3 0.265/137.1. All 3e-4 settings were too slow (pidi/idbal tail > 0.5).
FIX64 = "fixed:u=0.001"            # = DeepSeek default, so main64 de-duplicates it
DA64 = DA
PIDI64 = "pidi:k=0.001"
IDBAL64 = "idbal:ki=0.003,kd=0.003"
E64 = dict(n_expert=64, top_k=8, d_ff=128)  # same rule (0.164 / 146.4); ki=kd=3e-3 degrades at d=16, 6e-3 goes unstable (tail 1.82)


def suite(name, seeds):
    S = range(seeds)
    R = []
    if name == "smoke":
        for c in ("aux:alpha=0.01", "fixed:u=0.002", "delayaware"):
            R.append(dict(ctrl=c, delay=2, schedule="fw:0.5,wiki:0.5", seed=0))
    if name == "mvp":
        for s in S:
            for c in ("aux:alpha=0.01", "fixed:u=0.001", "delayaware"):
                R.append(dict(ctrl=c, delay=0, schedule="fw", seed=s))
    if name == "delay":
        for s in S:
            for d in (4, 16):
                for c in ("fixed:u=0.001", "fixed:u=0.0003", "delayaware", "delayaware:smith=false"):
                    R.append(dict(ctrl=c, delay=d, schedule="fw", seed=s))
    if name == "shift":
        for s in S:
            for d in (0, 16):
                for c in (("aux:alpha=0.01", "fixed:u=0.001", "fixed:u=0.0003", DA) if d == 0
                          else ("fixed:u=0.001", "fixed:u=0.0003", DA)):
                    R.append(dict(ctrl=c, delay=d, schedule=SHIFT, seed=s))
    if name == "final":   # pre-specified: primary (A) and low-gain ablation (B) on the 3 reporting seeds
        for s in S:
            for d in (0, 4, 16):
                for c in (DA, "delayaware:umax=0.001,eta=0.25"):
                    R.append(dict(ctrl=c, delay=d, schedule="fw", seed=s))
    if name == "rate":    # d=16, seed 0: update-rate and component ablations around the primary setting
        for s in S:       # seeds 0..S-1 (seed 0 already done is skipped by the resume logic)
            for c in ("fixed:u=0.003", "fixed:u=0.01", DA + ",hi=0.0,lo=0.0", DA + ",eta=0.9",
                      "delayaware:umax=0.003", "delayaware:umax=0.0003"):
                R.append(dict(ctrl=c, delay=16, schedule="fw", seed=s))
    if name == "pidtune":   # comparators from the 2026 preprints, gains screened on the NON-reporting seed 10 (same protocol as 'tune')
        for d in (0, 16):
            for c in ("pidi:k=0.0003", "pidi:k=0.001", "pidi:k=0.003",
                      "idbal:ki=0.001,kd=0.001", "idbal:ki=0.003,kd=0.003", "idbal:ki=0.006,kd=0.006"):
                R.append(dict(ctrl=c, delay=d, schedule="fw", seed=10))
    if name in ("pid", "pidshift"):   # comparators at their tuned gains (EDIT PIDI/IDBAL below after looking at 'pidtune'), seeds 0..S-1
        for s in S:
            for d in ((0, 4, 16) if name == "pid" else (0, 16)):
                for c in (PIDI, IDBAL):
                    R.append(dict(ctrl=c, delay=d, schedule="fw" if name == "pid" else SHIFT, seed=s))
    if name == "tune":   # controller-strength screening on a NON-reporting seed (10); equal effort for the fixed rate
        for d in (0, 16):
            for c in ("fixed:u=0.0003", "fixed:u=0.001", "delayaware", "delayaware:eta=0.25", "delayaware:eta=0.1",
                      "delayaware:eta=0.05", "delayaware:eta=0.1,hi=0.15,lo=0.075", "delayaware:umax=0.001"):
                R.append(dict(ctrl=c, delay=d, schedule="fw", seed=10))
    if name == "tune64":   # Hou & Yurtsever: best gains fall with E, so every controller gets the same 2-3 point screen
        for d in (0, 16):
            for c in ("fixed:u=0.0003", "fixed:u=0.001", DA, "delayaware:umax=0.0003",
                      "pidi:k=0.0003", "pidi:k=0.001", "pidi:k=0.003",
                      "idbal:ki=0.0003,kd=0.0003", "idbal:ki=0.001,kd=0.001", "idbal:ki=0.003,kd=0.003"):
                R.append(dict(ctrl=c, delay=d, schedule="fw", seed=10))
    if name == "main64":
        for s in S:
            for d in (0, 16):
                cs = (["aux:alpha=0.01"] if d == 0 else []) + ["fixed:u=0.001", FIX64, DA64, PIDI64, IDBAL64]
                for c in dict.fromkeys(cs):          # drops FIX64 if it equals the DeepSeek default
                    R.append(dict(ctrl=c, delay=d, schedule="fw", seed=s))
    if name == "jitter16":
        for s in S:
            for mode in ("jitter", "loaddep"):
                for c in ("fixed:u=0.001", DA, IDBAL):
                    R.append(dict(ctrl=c, delay=16, delay_mode=mode, schedule="fw", seed=s))
    if name.endswith("64"):
        R = [dict(r, **E64) for r in R]
    return R


def write_summary(out):
    rows = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(out, "*", "summary.json")))]
    keys = list(dict.fromkeys(k for r_ in rows for k in r_))
    with open(os.path.join(out, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader(); w.writerows(rows)
    print(f"{len(rows)} runs -> {os.path.join(out, 'summary.csv')}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", nargs="+", default=["mvp"])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--tokens", type=float, default=25e6)
    ap.add_argument("--preset", default="small")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--out", default="results/main")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--eval-windows", type=int, default=1024)
    ap.add_argument("--trace-tokens", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--ms-per-step", type=float, default=0.0, help="measured step time for the time estimate")
    ap.add_argument("--profile-first", action="store_true", help="export a profiler trace for the first run")
    ap.add_argument("--shard", default="", help="i/N: run only runs i, i+N, ... (Slurm array); summary.csv is NOT written")
    ap.add_argument("--collect", action="store_true", help="only rebuild <out>/summary.csv from finished runs")
    a = ap.parse_args()
    if a.collect:
        return write_summary(a.out)
    runs = [(s, r) for s in a.suite for r in suite(s, a.seeds)]
    if a.shard:
        i, n = map(int, a.shard.split("/"))
        runs = runs[i::n]
    steps = int(a.tokens // (a.batch * (64 if a.preset == "tiny" else 256)))
    if a.dry_run:
        for s, r in runs:
            print(s, r)
        est = f"~{len(runs) * steps * a.ms_per_step / 3.6e6:.1f} h (estimate: {a.ms_per_step} ms/step x {steps} steps x {len(runs)} runs, excl. eval)" \
            if a.ms_per_step else "(pass --ms-per-step from scripts/throughput.py for a time estimate)"
        print(f"{len(runs)} runs, {steps} steps each. {est}")
        return
    from moe_lb.model import make_cfg
    from moe_lb.data import load_corpora
    cfg = make_cfg(a.preset)          # vocab only (same for every expert shape)
    corpora = load_corpora(a.data_dir, cfg.vocab, a.synthetic, 0)
    os.makedirs(a.out, exist_ok=True)
    for n, (s, r) in enumerate(runs):
        args = Args(preset=a.preset, tokens=a.tokens, batch=a.batch, synthetic=a.synthetic, data_dir=a.data_dir,
                    device=a.device, eval_every=a.eval_every, eval_windows=a.eval_windows,
                    trace_tokens=a.trace_tokens, profile=(a.profile_first and n == 0), **r)
        args.out = os.path.join(a.out, args.name())
        if os.path.exists(os.path.join(args.out, "summary.json")):
            print(f"[{n+1}/{len(runs)}] skip (done) {args.name()}")
            continue
        print(f"[{n+1}/{len(runs)}] suite={s}")
        run(args, corpora=corpora)
        if not a.shard:                   # concurrent array tasks would race on summary.csv -> use --collect at the end
            write_summary(a.out)


if __name__ == "__main__":
    main()