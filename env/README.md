# Hardware and software used for each result

| Result folder | Hardware | Software |
|---|---|---|
| `results/main`, `results/tune`, `results/jitter`, `results/roofline/rtx5070ti` | 1 x NVIDIA GeForce RTX 5070 Ti (16 GB, sm_120), Windows workstation | PyTorch 2.10.0+cu130, CUDA 13.0; full freeze in `requirements-rtx5070ti-workstation.freeze.txt` (see its header) |
| `results/e64` | 1 x NVIDIA H200 per run (Slurm array) | `requirements-h200-cluster.lock.txt` |
| `results/h200_2node`, `results/h200_jitter`, `results/roofline/h200`, `results/roofline/comm_2node.json` | 2 nodes x 1 NVIDIA H200, RoCE (Mellanox mlx5, 200 Gb/s per port; `results/h200_2node/network.txt`, `nodes.txt`) | CPython 3.11, PyTorch 2.14.1+cu130, CUDA 13.0, NCCL 2.30.7, driver 580.95 (`results/h200_2node/versions.txt`, `requirements-h200-cluster.lock.txt`) |
| `results/sim`, `results/sim_pid`, `results/jitter_sim` | CPU | any environment from `requirements.txt` |
| Verification of this repository (tests, `./reproduce.sh`) | CPU, Linux x86_64 | CPython 3.13, PyTorch 2.15.0, `requirements-cpu-verified.lock.txt` |

Every `summary.csv` row also records `device` and `torch` for that run. Step times in `results/main` are **not**
comparable across runs: the workstation GPU was sometimes shared (identical configs show 99-185 ms/step). Use
`results/roofline` for timing claims.

Model: our own PyTorch implementation (`moe_lb/model.py`), trained from scratch; no pretrained weights are used. The only
downloaded artifact besides the corpora is the GPT-2 BPE tokenizer (see `DATA.md`).
