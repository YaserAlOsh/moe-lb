#!/usr/bin/env python3
"""Communication "roofline" (docs/roofline.md step 5): NCCL all-reduce time vs message size, alpha-beta fit.

  time(bytes) ~= alpha + bytes / beta        alpha = fixed latency (flat part), beta = bandwidth (slope)

Measure (2 ranks, e.g. 2 H200 nodes; see slurm/roofline_h200.sbatch):
  torchrun --nnodes=2 --nproc_per_node=1 ... scripts/comm_bench.py measure --out results/roofline/comm_2node.json
Plot (no GPU needed; one curve per json):
  python scripts/comm_bench.py plot results/roofline/comm_*.json

The sweep uses fp32 tensors like the training script, from 256 B to 512 MB, plus the two messages that matter:
the telemetry counts (n_layer x E fp32: 384 B at E=16) and the flat gradient (all parameters, fp32: ~318 MB).
"""
from __future__ import annotations

import argparse, json, os, statistics, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

STEP_MS = 63.0      # measured 2-node H200 step time (results/h200_2node/h200_summary.csv, step_ms ~62.5-63.2)


def measure(a):
    import torch
    import torch.distributed as dist
    from moe_lb import model as MM
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    cfg16 = MM.make_cfg("small")
    cfg64 = MM.make_cfg("small", n_expert=64, top_k=8, d_ff=128)
    marks = {"telemetry E=16": cfg16.n_layer * cfg16.n_expert * 4,
             "telemetry E=64": cfg64.n_layer * cfg64.n_expert * 4,
             "gradients": MM.param_counts(cfg16)["total"] * 4}
    sizes = sorted(set([256 << i for i in range(22)] + list(marks.values())))        # 256 B ... 512 MB
    res = []
    for nbytes in sizes:
        x = torch.ones(nbytes // 4, device="cuda")
        iters = 200 if nbytes <= 1 << 20 else (50 if nbytes <= 64 << 20 else 15)
        for _ in range(10):
            dist.all_reduce(x)
        torch.cuda.synchronize(); dist.barrier()
        ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(iters)]
        for s, e in ev:
            s.record(); dist.all_reduce(x); e.record()
        torch.cuda.synchronize()
        ts = sorted(s.elapsed_time(e) / 1e3 for s, e in ev)
        t = statistics.median(ts)
        busbw = 2 * (world - 1) / world * nbytes / t                    # NCCL "bus bandwidth" convention
        res.append(dict(bytes=nbytes, t_med=t, t_p10=ts[len(ts) // 10], t_p90=ts[9 * len(ts) // 10],
                        algbw=nbytes / t, busbw=busbw))
        if rank == 0:
            print(f"{nbytes:>12,d} B  {t*1e6:10.1f} us   busbw {busbw/1e9:7.2f} GB/s", flush=True)
        del x
    if rank == 0:
        small = [r["t_med"] for r in res if r["bytes"] <= 4096]
        alpha = statistics.median(small)
        big = [r for r in res if r["bytes"] >= 64 << 20]
        beta = statistics.median(r["bytes"] / max(r["t_med"] - alpha, 1e-9) for r in big)
        out = dict(label=a.label, world=world, gpu=torch.cuda.get_device_name(0), torch=torch.__version__,
                   nccl=".".join(map(str, torch.cuda.nccl.version())), alpha_s=alpha, beta_Bps=beta,
                   marks=marks, step_ms=a.step_ms, results=res)
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        json.dump(out, open(a.out, "w"), indent=1)
        print(f"alpha = {alpha*1e6:.1f} us, beta = {beta/1e9:.1f} GB/s (algbw), "
              f"half-bandwidth size n_1/2 = alpha*beta = {alpha*beta/1e6:.2f} MB")
        for k, v in marks.items():
            print(f"  {k:15s} {v:>12,d} B -> model {1e6*(alpha + v/beta):9.1f} us")
        print("->", a.out)
    dist.destroy_process_group()


def plot(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#666666", "xtick.color": "#666666", "ytick.color": "#666666"})
    colors = ["#257de0", "#f47230", "#00b894", "#6a4ce2"]
    fig, ax = plt.subplots(figsize=(8, 5))
    marks, step_ms = {}, STEP_MS
    for c, path in zip(colors, a.files):
        d = json.load(open(path))
        b = np.array([r["bytes"] for r in d["results"]], float)
        t = np.array([r["t_med"] for r in d["results"]])
        lo = np.array([r["t_p10"] for r in d["results"]]); hi = np.array([r["t_p90"] for r in d["results"]])
        ax.fill_between(b, lo * 1e3, hi * 1e3, color=c, alpha=0.15, lw=0)
        ax.plot(b, t * 1e3, "o", ms=4, color=c,
                label=f"{d['label']} (measured; alpha {d['alpha_s']*1e6:.0f} us, beta {d['beta_Bps']/1e9:.0f} GB/s)")
        xx = np.logspace(np.log10(b.min()), np.log10(b.max()), 200)
        ax.plot(xx, (d["alpha_s"] + xx / d["beta_Bps"]) * 1e3, color=c, lw=1.5, alpha=0.8)
        marks.update(d["marks"]); step_ms = d.get("step_ms", step_ms)
        for k, v in d["marks"].items():
            if k == "telemetry E=64":
                continue
            tm = (d["alpha_s"] + v / d["beta_Bps"]) * 1e3
            ax.scatter([v], [tm], s=90, facecolors="none", edgecolors="#191919", lw=1.5, zorder=5)
            big = v > 1e6
            ax.annotate(f"{k}\n{v/1e6:.0f} MB -> {tm:.1f} ms" if big else f"{k}\n{v} B -> {tm*1e3:.0f} us",
                        (v, tm), textcoords="offset points", xytext=(-12, 4) if big else (8, 10),
                        ha="right" if big else "left", fontsize=8, color="#191919")
    ax.axhline(step_ms, color="#666666", ls=(0, (4, 3)), lw=1)
    ax.text(300, step_ms * 0.72, f"one training step on 2 H200 nodes (~{step_ms:.0f} ms)", fontsize=8, color="#666666")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("all-reduce message size (bytes)")
    ax.set_ylabel("time (ms), median; band = p10-p90")
    ax.set_title("All-reduce time: flat = latency-bound, slope = bandwidth-bound", loc="left", fontsize=10)
    ax.grid(True, which="major", color="#e6e6e6", lw=0.6)
    ax.legend(fontsize=8, frameon=False, loc="upper left", bbox_to_anchor=(0.0, 0.85))
    fig.tight_layout()
    out = a.out or os.path.join(os.path.dirname(a.files[0]), "comm_roofline.png")
    fig.savefig(out, dpi=150)
    print("->", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("measure")
    m.add_argument("--out", default="results/roofline/comm_2node.json")
    m.add_argument("--label", default="2 nodes x 1 H200 (RoCE)")
    m.add_argument("--step-ms", type=float, default=STEP_MS)
    p = sub.add_parser("plot")
    p.add_argument("files", nargs="+")
    p.add_argument("--out", default="")
    a = ap.parse_args()
    measure(a) if a.cmd == "measure" else plot(a)
