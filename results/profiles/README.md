# Profiler traces

Chrome-trace JSON files from `torch.profiler` (open in https://ui.perfetto.dev or `chrome://tracing`).

| Expected file | Produced by | Hardware |
|---|---|---|
| `rtx5070ti_train_step_profile_trace.json` | `scripts/bench.py --profile-first` (first run of the `mvp` suite; written as `profile_trace.json` in that run's folder) | RTX 5070 Ti |
| `rtx5070ti_throughput_trace.json` | `scripts/throughput.py --preset small --batch 32 --steps 20 --profile` (written as `trace.json` in its `--out` folder) | RTX 5070 Ti |
| `h200_*` (optional) | the same two commands on an H200 | H200 |

The roofline per-part timings (`results/roofline/*/parts.json`) come from the profiler but `scripts/roofline.py` does not save a trace.

The traces are not in git. They are in the Zenodo archive (see the main README) at the paths where they were written
(for example `results/main/<run>/profile_trace.json`, `results/throughput/trace.json`); this folder only documents them.
