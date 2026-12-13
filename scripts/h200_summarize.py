"""Collect results/h200/*/summary.json into results/h200/h200_summary.csv + a per-config mean table (hardware kept separate)."""
import argparse, glob, json, os, pandas as pd
ap = argparse.ArgumentParser(); ap.add_argument("--root", default="results/h200"); a = ap.parse_args()
rows = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(a.root, "*", "summary.json")))]
if not rows: raise SystemExit("no runs found")
d = pd.DataFrame(rows); d.to_csv(os.path.join(a.root, "h200_summary.csv"), index=False)   # ALL runs, incl. smoke/probe
full = d["steps"] == d["steps"].max()   # smoke/probe runs share the OUT dir; keep only full-length runs in the mean table
if (~full).any(): print("excluded short runs:\n" + d.loc[~full, ["name", "steps", "final_fw_ppl"]].to_string(index=False))
d = d[full]
k =["ctrl", "telemetry", "period", "min_lag", "ballast_mb", "d_hat"]
if "delay_mode" in d:                      # variable-delay runs (slurm/h200_jitter.sbatch); older runs = fixed
    d["delay_mode"] = d["delay_mode"].fillna("fixed"); k.append("delay_mode")
g = d.groupby(k).agg(n=("seed", "count"), fw_ppl=("final_fw_ppl", "mean"), tail_maxvio=("tail_maxvio", "mean"),
    drop_pct=("mean_drop", lambda s: 100 * s.mean()), stale_med=("staleness_median", "mean"), stale_p95=("staleness_p95", "mean"),
    stale_max=("staleness_max", "max"), comm_ms=("comm_ms_median", "mean"), step_ms=("step_ms", "mean"),
    tok_s=("tokens_per_s", "mean"), bias_div=("bias_divergence_across_ranks", "max")).round(4)
open(os.path.join(a.root, "h200_tables.md"), "w").write(g.to_markdown()); print(g.to_markdown())
