# Delay-aware bias control for auxiliary-loss-free MoE load balancing

Course project for COSC738 High Performance Computing (Khalifa University, Fall 2026). Paper: [`paper/MoE_final_report.pdf`](paper/MoE_final_report.pdf).

Auxiliary-loss-free load balancing (Wang et al. 2024; DeepSeek-V3) adds a per-expert bias to the router scores for
top-k selection only and nudges it after every step from the observed expert loads. This is a feedback loop, and in
distributed training the load measurement can arrive *d* steps late. This repository contains:

- a small dropless MoE language model (79.5M total / 30.0M active parameters, 6 layers, E=16 top-2 or E=64 top-8) and
  its trainer, with the delay imposed on the load signal in software (`moe_lb/`);
- the balancing controllers: auxiliary loss, fixed-rate sign update (DeepSeek), PID(I), ID Balancing and our
  delay-aware bounded-step controller (`moe_lb/controllers.py`), plus a CPU simulator that runs the *same* controller code;
- 2-node H200 data-parallel training with real asynchronous telemetry (`scripts/train_ddp.py`, `slurm/`);
- every raw result behind the paper (`results/`), the scripts that turn them into its tables and figures, and a
  roofline analysis.

What is new and what is not: [`NOVELTY.md`](NOVELTY.md).

## Quick start (CPU, no GPU needed)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q tests        # correctness tests, ~1-2 min on CPU
bash reproduce.sh                # ONE command: paper figures + all report tables from results/
```

[`reproduce.sh`](reproduce.sh) (or `make figure`) writes to `build/reproduce/`: Tables I-V and every number quoted in the text
(`report_numbers.json`), checked to be byte-identical to `paper/tables/`; **Fig. 2** (all-reduce time vs message size,
`comm_allreduce.pdf`); the headline result as a plot (`fig_sweep.pdf`: tail MaxVio vs imposed delay for every
controller, E=16 and E=64); and **Fig. 1** (limit-cycle spectrum) once the `hist.npz` archive is unpacked (see "Large
artifacts" below). It keeps seeds 0-2 only (seed 10 was the tuning seed) and drops smoke runs.

## Repository layout

| Path | Content |
|---|---|
| `moe_lb/` | model (`model.py`), controllers, delay models, trainer, metrics, data loading, simulator, serving bridge |
| `scripts/` | training (`train.py`, `train_ddp.py`, `bench.py` suites), data prep, simulator sweeps, analysis and figure scripts, roofline and all-reduce benchmarks, `report_numbers.py` (paper tables) |
| `tests/` | CPU correctness tests (see below) |
| `results/` | raw benchmark CSVs/JSON for every run, simulator outputs, generated tables and figures ([`results/README.md`](results/README.md)) |
| `paper/` | LaTeX source, tables, figures and PDF of the report (`make paper` rebuilds it); [`paper/SOURCES.md`](paper/SOURCES.md) maps every number in the paper to its result file |
| `docs/` | stability derivations ([`docs/stability.md`](docs/stability.md)), related-work check ([`docs/related_work.md`](docs/related_work.md)), roofline method ([`docs/roofline.md`](docs/roofline.md)), multi-node telemetry notes ([`docs/multinode_telemetry.md`](docs/multinode_telemetry.md)), plain-language HTML explainer ([`docs/explainer/index.html`](docs/explainer/index.html)) |
| `env/` | lockfiles and hardware/software metadata ([`env/README.md`](env/README.md)) |
| `slurm/` | Slurm job scripts for the H200 runs (fill in your account and modules) |
| [`notebooks/reproduce.ipynb`](notebooks/reproduce.ipynb) | walk-through of tests, theory checks, simulator and result tables |
| [`DATA.md`](DATA.md) | datasets, tokenizer, splits, licences, how to rebuild `data/` |

## Correctness tests

`python -m pytest -q tests` covers:

- **controllers** (`test_controllers.py`): limit-cycle period 2(2d+1) and amplitude u·g·(2d+1) of the delayed sign rule,
  the linear stability bound K < 2 sin(π/(2(2d+1))), Smith compensation, deadband/hysteresis and step bound, PID(I) and
  ID Balancing update rules;
- **model** (`test_model.py`): bias used for selection only, gates from raw scores, load-count accounting, auxiliary loss,
  output independent of expert order (bitwise, in fp32, bf16 and bf16 autocast);
- **trainer** (`test_train.py`): equal-token budget, delay line, shift schedule, determinism, logging;
- **delay models** (`test_delay.py`): constant, jitter and load-dependent delay;
- **serving bridge** (`test_bridge.py`): LRU/LFU cache; an optional cross-check against the Project 3 code runs if
  `PROJECT03_DIR` points to it, otherwise it is skipped;
- **analysis pipeline** (`test_reproduce.py`): the paper tables regenerate exactly from `results/`, and every reported
  cell has exactly seeds 0, 1, 2.

## Reproducing from scratch (GPU)

All experiments are finished; these are the commands that produced them. Times are for one RTX 5070 Ti (~100 ms/step,
about 5 minutes per 25M-token run).

```bash
python scripts/prepare_data.py --out data --fw-tokens 60e6                 # corpora, see DATA.md
python scripts/throughput.py --preset small --batch 32 --steps 20 --profile # smoke test + profiler trace
# E=16 study, 3 seeds, 25M tokens per run (resumable; summary.csv updated after every run)
python scripts/bench.py --suite mvp   --tokens 25e6 --trace-tokens 65536 --out results/main --profile-first
python scripts/bench.py --suite delay --tokens 25e6 --trace-tokens 65536 --out results/main
python scripts/bench.py --suite shift --tokens 25e6 --trace-tokens 65536 --out results/main
python scripts/bench.py --suite rate  --tokens 25e6 --out results/main
python scripts/simulate.py --out results/sim                               # controller simulator (CPU)
python scripts/analyze.py --sim results/sim --runs results/main --bridge --out results/figs
```

E=64, variable-delay and 2-node H200 runs: `slurm/*.sbatch` and [`docs/multinode_telemetry.md`](docs/multinode_telemetry.md).
Roofline: `scripts/roofline.py`, `scripts/comm_bench.py`, [`docs/roofline.md`](docs/roofline.md).

A single run, for example the delay-aware controller at an imposed 16-step delay:

```bash
python scripts/train.py --preset small --ctrl delayaware:umax=0.001 --delay 16 --tokens 25e6 --seed 0 --out results/example
```

## Environment

`requirements.txt` lists the direct dependencies. Exact versions:
`env/requirements-h200-cluster.lock.txt` (H200 runs), `env/requirements-rtx5070ti-workstation.freeze.txt` (workstation
runs; PyTorch 2.10.0+cu130), `env/requirements-cpu-verified.lock.txt` (the CPU environment used to verify the tests and
`./reproduce.sh`). No pretrained model weights are used; the model is trained from scratch, and the only downloaded
artifacts are the corpora and the GPT-2 tokenizer (`DATA.md`).

## Large artifacts not in git

Per-run load/bias histories (`hist.npz`, about 520 MB; needed for Fig. 1 and the oscillation analysis), routing traces
(`trace_wiki_val.npz`, serving bridge) and profiler traces are too large for the repository. They are published as a
Zenodo archive: https://zenodo.org/records/25102752 (DOI 10.5281/zenodo.25102752). The archive keeps the `results/...` paths, so unpacking it at
the repository root puts every file into its run folder; `MANIFEST_SHA256.txt` in the archive lists a checksum per file.

## Known limitations

- Delay is imposed in software except in the H200 runs, where the natural staleness was only 0-1 steps.
- Data-parallel training on at most two GPUs; one model size per E; 25M tokens per run; 3 seeds per cell.
- The delay-aware rule needs the delay to be known; ID Balancing balances better at long and variable delay.
- The stability analysis is local and linear; the simulator over-predicted the controller's benefit.
- Step times in `results/main` are not comparable across runs (the GPU was shared); use `results/roofline`.
- Dropless model: "dropped tokens" are would-be drops at capacity factor 1.25.
- Custom PyTorch model, not a Hugging Face model class; experts run in a Python loop (see `docs/roofline.md`).

## Licence

Code: MIT (`LICENSE`). The datasets keep their own licences (`DATA.md`).
