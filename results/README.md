# Raw results

Every training run has its own folder named `<controller>__d<delay>__<schedule>[__E64k8f128]__s<seed>` with:

| File | Content |
|---|---|
| `summary.json` | one row of final metrics (the same row as in the folder's `summary.csv`) |
| `steps.csv` | per-step loss, MaxVio, CV, would-be drops, bias statistics, step time |
| `evals.csv` | periodic validation (FineWeb-Edu and WikiText perplexity, MaxVio on held-out data) |
| `stale.csv` | (multi-node runs only) per-step age of the load measurement the controller used |

| Folder | Experiment | Hardware |
|---|---|---|
| `main/` | E=16 main study: delay 0/4/16, distribution shift, update-rate ablation, PID(I) / ID Balancing comparison, 3 seeds (+ tuning seed 10) | RTX 5070 Ti |
| `tune/` | E=16 tuning runs (seed 10 only) | RTX 5070 Ti |
| `jitter/` | variable delay (jitter / load-dependent, mean 16) | RTX 5070 Ti |
| `e64/` | E=64, top-8, d_ff=128, same parameter count | 1 x H200 per run |
| `h200_2node/` | 2 nodes x 1 H200, real telemetry: sync / async (min lag 8 + 64 MB ballast) / sampled every 16 | 2 x H200, RoCE |
| `h200_jitter/` | 2 nodes x 1 H200, variable delay + ID Balancing at constant lag 8 | 2 x H200, RoCE |
| `roofline/` | ceilings, per-part step times, all-reduce sweep, plots | RTX 5070 Ti, H200 |
| `sim/`, `sim_pid/`, `jitter_sim/` | controller simulator (simulated plant, **not** training) | CPU |
| `figs/` | tables and figures produced by `scripts/analyze.py`, `scripts/paper_figs.py`, `scripts/audit.py` | - |
| `profiles/` | profiler traces (see `profiles/README.md`) | - |

**Seeds:** 0, 1, 2 are reported. Seed 10 was used only to choose gains and is never in a reported mean. Runs with fewer
than 3051 steps are smoke tests. Column definitions: `moe_lb/metrics.py` and `scripts/analyze.py`; the headline metric
is `tail_maxvio` (mean MaxVio over the last 20% of steps, lower is better).

**Not in git (too large):** per-run `hist.npz` (full per-step load and bias history `[steps, layers, experts]`, about
500 MB in total; needed for the spectrum / limit-cycle figures) and `trace_wiki_val.npz` (routing traces for the serving
bridge). They are published as a release archive: see the main README.
