# Where every number in the report comes from

All paths are relative to the repository root. "Frozen" numbers are produced by
`scripts/report_numbers.py`, which reads only the result CSVs, keeps seeds 0, 1 and 2 (it drops tuning seed 10) and drops
runs shorter than 3051 steps (the smoke tests). Its outputs are `tables/*.tex` (pasted into the paper verbatim) and
`report_numbers.json` (every mean, sd and same-seed difference).

To regenerate: `./reproduce.sh` (or `python scripts/report_numbers.py . <outdir>`; needs pandas and matplotlib).

## Tables and figures
| Item | Source |
|---|---|
| Table I (comparison, E=16 and E=64) | `results/main/summary.csv`, `results/e64/summary.csv`, schedule `fw` -> `tables/tab_compare.tex` |
| Table II (ablations, d=16) | `results/main/summary.csv`, columns `tail_maxvio`, `jitter`, `mean_drop` -> `tables/tab_ablation.tex` |
| Table III (distribution shift) | `results/main/summary.csv`, schedule `fw:0.4,wiki:0.3,fw:0.3`, column `settle_after_shift` (threshold MaxVio 0.25, 10-step moving average, `moe_lb/metrics.py:settle_time`) -> `tables/tab_shift2.tex` (d=0 and d=16, FineWeb and WikiText PPL) |
| Table IV (2x H200) | `results/h200_2node/h200_summary.csv` (3051-step runs only) -> `tables/tab_h200.tex` |
| Table V (variable delay) | `results/h200_jitter/h200_summary.csv` (jitter, loaddep and the ID Balancing constant-lag-8 runs), `results/h200_2node` async runs, `results/jitter/summary.csv` (column `age_mean`), `results/main` d=16 |
| Roofline numbers in the text | `results/roofline/rtx5070ti/summary.md` and `results/roofline/h200/summary.md` (`parts.json`); per-layer parts x 6; plot `results/roofline/roofline_rtx5070ti.png` (not in the 4-page paper) |
| Fig. 1 spectrum | `results/figs/fig_spectrum.png` (made by `scripts/paper_figs.py` from `hist.npz`: second half of training, all layers and experts, mean over seeds 0-2) |
| Fig. 2 all-reduce | `figures/comm_allreduce.pdf` from `scripts/comm_fig.py results/roofline/comm_2node.json` (alpha 29.0 us, beta 16.04 GB/s) |
| Delay-sweep plot (repo only, not in the 4-page paper) | `fig_sweep.pdf` from `scripts/report_numbers.py` (same data as Table I) |

## Numbers in the text that are not in a table
| Claim | Source |
|---|---|
| Limit-cycle period and amplitude, stability bound, verified to within 2% | `docs/stability.md` results 1-2; `tests/test_controllers.py` |
| Spectrum peaks 66.3 / 66.3 / 69.3 steps | `docs/stability.md`, "Real-training findings" |
| Slow swing 0.073 measured vs 0.072 predicted (E=16); 0.045 vs 0.059 (E=64); g = 7.61 / 6.17; fast noise 0.07-0.08 | `docs/explainer/data.js`, key `oscillation` (made by `scripts/build_explainer_data.py` from `hist.npz`, fixed rate, seeds 0-2, last 20%). Prediction = u*g*(2d+1)/sqrt(12) = 0.001*7.61*33/3.464 = 0.0725 (std of a triangle wave). The hist.npz files are in the Zenodo archive, not in git. |
| g varies by more than 10x (1-61); first controller version saturated on about 35% of steps | `docs/stability.md`, "Real-training findings" |
| Tuning-seed numbers (ID Bal. 3e-3: 0.209, 6e-3: 1.82 at d=16; 0.154 / 0.148 at d=0) | `results/main/summary.csv`, rows with seed 10 (used only to justify the choice of gains, never in a mean) |
| Gains chosen per E | seed-10 rows of `results/main/summary.csv` and `results/e64/summary.csv` |
| Natural staleness 0.5 mean, p95 1, 48 ms comm, 83 ms step | `results/h200_2node/h200_summary.csv`, row `smoke_async` (100 steps, seed 99) |
| NVLink and TCP probes also about one step | `docs/multinode_telemetry.md` (short probe runs; those folders are not in this repository) |
| Async 63.4 vs sync 65.3 ms (all runs); sd up to 3.3 ms | `report_numbers.json` keys `h200_step_*` and `tab_h200.tex` |
| Short probes showed rank bias divergence up to 1.75e-3 | `docs/multinode_telemetry.md` |
| Simulator: d_hat=0 diverges at d>=4; half the delay is worse; Smith adds little | `README.md` simulator section; `docs/stability.md` result 3 |
| Simulator variable delay: 0.078 vs 0.076 (jitter cv 0.5, d=8) | `results/jitter_sim/delay_sim.md` |
| Ceilings (92 TFLOP/s, 712 GB/s, 7.4 us; 790 TFLOP/s, 4276 GB/s, 3.7 us) | `results/roofline/*/summary.md` |
| fill_ + add_ = 89% of expert-loop GPU time; GEMMs ~6%; 47 -> 5 ms per layer; 23% busy / 1224 kernels; 2.9 ms bmm | `docs/roofline.md` (profiler op breakdown) and `results/roofline/rtx5070ti/summary.md` |
| 1.51 vs 1.52 TFLOP per step | `results/roofline/rtx5070ti/summary.md`, row `step`, column GFLOP |
| Sampling floor sqrt((E-1)/(Nk)) = 3.0% for N=8192, k=2, E=16 | `docs/stability.md` result 6 (formula; that file evaluates it at N=4096, i.e. 4.3%) |
| Hyperparameters (lr 1e-3, warm-up 100, wd 0.1, batch 32, seq 256) | `moe_lb/train.py` `Args`, `moe_lb/model.py` |
| Controller defaults (eta 0.5, hi 0.08, lo 0.04, gain re-estimated every 20 steps) | `moe_lb/controllers.py` `DelayAware`, `moe_lb/train.py` |

## References
Both close-related papers were checked against their arXiv PDFs on 2026-12-11: Hou & Yurtsever (arXiv 2611.09252: one-step
delay, no analytic gain bound vs delay) and Jin et al. (arXiv 2609.39137, Qwen team: the update rule as implemented, defaults
k_i = k_d = 6e-3, no delayed feedback). The `VERIFY` entries from the old `refs.bib` (Han et al., LASER, Replicate-and-Quantize)
are **not cited**, because their author lists could not be confirmed.

## Added 2026-12-11 (shift table with d=0 and d=16)
| Claim | Source |
|---|---|
| Shift table (d=0 and d=16, FW and Wiki PPL, settled events) | `results/main/summary.csv`, schedule `fw:0.4,wiki:0.3,fw:0.3` -> `tables/tab_shift2.tex` |
| Common WikiText target 314.1 reached at 12.3M tokens by every shift run | `results/figs/tables.md`, "Tokens to target WikiText PPL" (1.2288e+07 for all shift rows; eval granularity limits resolution) |
| Shift-suite step time 101.2-104.2 ms per controller (uncontended suite) | `report_numbers.json` key `shift_suite_step_by_ctrl`; `results/figs/audit.md` marks the shift suite as clean |
