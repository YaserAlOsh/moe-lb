# Multi-node experiment: real telemetry staleness on 2 x H200

`scripts/train_ddp.py` runs 2-rank data-parallel training of the same model with three ways of delivering the global
expert loads to the bias controller:

| `--telemetry` | What happens | Delay seen by the controller |
|---|---|---|
| `sync` | load counts are all-reduced every step before the update | 0 steps |
| `async` | non-blocking all-reduce, polled with `is_completed()`; the update uses the newest finished result. `--ballast-mb` adds a large message on the same fabric; `--min-lag` enforces a latency floor | measured per step (`stale.csv`) |
| `sampled` | the controller only sees the loads every `--sample-period` steps (emulates a sampling policy; the all-reduce still runs every step for logging) | 0 to period-1 |

Variable delay (`--delay-mode jitter|loaddep`, `moe_lb/delay.py`) draws the lag of each measurement with a given mean.

## Findings
- **Natural staleness is about 0-1 steps** on NVLink (1 node, 2 GPUs), on RoCE (2 nodes) and even over TCP sockets,
  because a slower network also stretches the step (the gradient all-reduce shares the fabric), so latency measured in
  steps stays near 1. Larger delays were therefore **injected** with `--min-lag 8` in the reported async runs.
- Async mode showed a small non-zero rank bias divergence (up to 1.75e-3) in some short probe runs; the reported
  3-seed runs have 0 (`bias_div` column). Reported as a limitation.
- H200 step times are communication- and launch-bound (Python expert loop); they are not a scaling claim.

## Running it (Slurm)
`slurm/h200_2node.sbatch` (2 nodes x 1 GPU; `SUITE=smoke|probe|main`), `slurm/h200_jitter.sbatch` (variable delay),
`slurm/h200_2gpu.sbatch` (1 node, 2 GPUs), `slurm/e64_array.sbatch` (E=64 runs), `slurm/roofline_h200.sbatch`.
Fill in `--account`, the `module load` line and the conda environment for your site. Summaries:
`python scripts/h200_summarize.py --root results/h200_2node`.

**RoCE note.** On our cluster NCCL picked different NICs on the two nodes (one with a link-local GID, one with an IPv4
GID) and failed with `ibv_modify_qp ... Invalid argument`. Pinning one HCA and GID index fixed it
(`NCCL_IB_HCA=mlx5_0 NCCL_IB_GID_INDEX=5`; the values are site-specific). TCP fallback: `NCCL_IB_DISABLE=1
NCCL_SOCKET_IFNAME=^lo`.
