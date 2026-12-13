#!/usr/bin/env python3
"""Roofline analysis of one training step (docs/roofline.md, steps 1-4 and the optional step 6).

  python scripts/roofline.py measure            # on an IDLE GPU: ceilings + per-part timings, E=16 and E=64
  python scripts/roofline.py plot               # plots every GPU measured so far (results/roofline/<tag>/)

measure writes results/roofline/<tag>/{ceilings,parts}.json and summary.md, where <tag> is derived from the GPU name.

Per part of the step (attention, router, expert GEMMs, dispatch/combine, LM head+loss, optimizer, and the whole step)
it records, forward+backward, under bf16 autocast, with the REAL modules of moe_lb.model:
  wall  : time per call with the host in the loop (what the training step pays),
  busy  : sum of GPU kernel time per call (torch.profiler); wall >> busy  => the GPU waits for the host (launch-bound),
  n_kern: kernels launched per call,
  flops, bytes: analytic estimates from the shapes (see analytic(); approximate: no cache reuse, rough elementwise
          traffic), giving arithmetic intensity = flops / bytes.
The expert loop is re-timed in isolation with exactly N*k/E rows per expert (a copy of the loop in MoE.forward), and
also as a batched GEMM (torch.bmm), which is the optional fix of step 6. The training code is NOT modified.
"""
from __future__ import annotations

import argparse, json, os, statistics, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
if sys.argv[1:2] != ["plot"]:     # plot needs no torch (and torch + matplotlib = two OpenMP runtimes on Windows)
    import torch
    import torch.nn.functional as F
    from moe_lb import model as MM
    BF16 = torch.bfloat16

ROOT = "results/roofline"
CONFIGS = {"e16": dict(n_expert=16, top_k=2, d_ff=512), "e64": dict(n_expert=64, top_k=8, d_ff=128)}
DEV = "cuda"


def sync():
    torch.cuda.synchronize()


def wall_time(fn, reps, warm=3, repeats=3):
    """Median over `repeats` of the mean wall time of `reps` back-to-back calls (host in the loop)."""
    for _ in range(warm):
        fn()
    sync()
    out = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        for _ in range(reps):
            fn()
        sync()
        out.append((time.perf_counter() - t0) / reps)
    return statistics.median(out)


def event_time(fn, reps, warm=3):
    """GPU time per call from CUDA events (for big kernels where launch cost is negligible)."""
    for _ in range(warm):
        fn()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    sync(); a.record()
    for _ in range(reps):
        fn()
    b.record(); sync()
    return a.elapsed_time(b) / 1e3 / reps


def kernel_stats(fn, reps=3):
    """(GPU-busy seconds per call = union of kernel intervals, kernels per call) from torch.profiler."""
    fn(); sync()
    acts = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    with torch.profiler.profile(activities=acts) as p:
        for _ in range(reps):
            fn()
        sync()
    iv = sorted((e.time_range.start, e.time_range.end) for e in p.events()
                if e.device_type == torch.autograd.DeviceType.CUDA)
    busy, cur_s, cur_e = 0.0, None, None
    for s, e in iv:                                   # union of intervals (kernels on different streams may overlap)
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                busy += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    if cur_e is not None:
        busy += cur_e - cur_s
    return busy * 1e-6 / reps, len(iv) / reps


# ----------------------------------------------------------------------------------------------------------- step 1
def ceilings():
    out = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__}
    best = 0.0
    sweep = {}
    for n in (1024, 2048, 4096, 8192):
        A, B = torch.randn(n, n, device=DEV, dtype=BF16), torch.randn(n, n, device=DEV, dtype=BF16)
        t = event_time(lambda: A @ B, reps=max(5, int(2e12 / (2 * n ** 3))))
        sweep[n] = 2 * n ** 3 / t
        best = max(best, sweep[n])
    out["matmul_bf16_flops"] = best
    out["matmul_sweep"] = sweep
    nbytes = 1 << 30                                  # 1 GiB copy: reads 1 GiB + writes 1 GiB
    src = torch.empty(nbytes // 4, device=DEV); dst = torch.empty_like(src)
    t = event_time(lambda: dst.copy_(src), reps=20)
    out["copy_bw"] = 2 * nbytes / t
    del src, dst
    # launch overhead: (a) eager PyTorch op incl. dispatch, host in the loop; (b) bare kernel on the GPU (CUDA graph)
    x = torch.zeros(1, device=DEV)
    out["eager_op_s"] = wall_time(lambda: x.add_(1), reps=2000)
    try:
        n = 500
        s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                x.add_(1)
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for _ in range(n):
                x.add_(1)
        out["graph_kernel_s"] = event_time(g.replay, reps=20) / n
    except Exception as ex:                           # CUDA graphs unavailable: record why, keep going
        out["graph_kernel_s"] = None
        out["graph_error"] = repr(ex)
    return out


# ------------------------------------------------------------------------------------------------------- step 3
def gemm(M, K, N, elt=2):
    """fwd+bwd of [M,K]@[K,N]: forward + dX + dW, each 2MKN FLOP and ~elt*(MK+KN+MN) bytes."""
    return 6.0 * M * K * N, 3.0 * elt * (M * K + K * N + M * N)


def add(*fb):
    return sum(f for f, _ in fb), sum(b for _, b in fb)


def analytic(cfg, batch):
    """(flops, bytes) per call, fwd+bwd. Per layer for attn/router/experts/dispatch, per step for head/optimizer."""
    N, d, E, k, f, V, S = batch * cfg.seq, cfg.d, cfg.n_expert, cfg.top_k, cfg.d_ff, cfg.vocab, cfg.seq
    P = MM.param_counts(cfg)["total"]
    m = N * k / E
    norm = (0.0, 24.0 * N * d)                                     # fp32 RMSNorm, fwd + bwd
    attn = add(norm, gemm(N, d, 3 * d), gemm(N, d, d),
               (3.5 * 2 * batch * S * S * d, 24.0 * N * d),        # causal flash attention, bwd ~2.5x fwd
               (0.0, 48.0 * N * d + 12.0 * N * d))                 # rope on q,k + autocast casts of x
    router = add(gemm(N, d, E), (10.0 * N * E, 40.0 * N * E + 64.0 * N * k))  # sigmoid/topk/gather + sort
    one = add(gemm(m, d, 2 * f), gemm(m, f, d),
              (6.0 * m * f, 18.0 * m * f),                         # silu(g) * up, fwd + bwd
              (0.0, 12.0 * (m * d + 3 * d * f) + 8.0 * m * d))     # bf16 casts of xs slice + weights, cat
    experts_fused = (E * one[0], E * one[1])
    # autograd of the slices xs[a:b], w13[e], w2[e] in the loop: each expert's backward materialises a ZERO-FILLED
    # gradient of the FULL tensor (fill_) and accumulates it (add_): ~16 B per element (4 write + 12 read/read/write),
    # per expert, for xs [N*k, d] fp32 and the expert weights [E, 3*d*f] fp32 -> grows like E*(N*k*d + E*3*d*f).
    slice_bwd = 16.0 * E * (N * k * d + E * 3 * d * f)
    experts = (experts_fused[0], experts_fused[1] + slice_bwd)
    dispatch = add(norm, (6.0 * N * k * d, 16.0 * N * k * d + 12.0 * N * k * d + 3 * (4.0 * N * k * d + 4.0 * N * d)))
    head = add(norm, gemm(N, d, V), (8.0 * N * V, 28.0 * N * V + 12.0 * d * V))   # logits.float(), CE fwd/bwd
    opt = (12.0 * P, 28.0 * P)                                     # fused AdamW, fp32 p, g, m, v
    L = cfg.n_layer
    step = add(*([attn, router, experts, dispatch] * L), head, opt)
    return dict(attn=attn, router=router, experts=experts, experts_bmm=experts_fused, experts_split=experts_fused,
                dispatch=dispatch,
                head_loss=head, optimizer=opt, step=step)


# ------------------------------------------------------------------------------------------------------- step 2
def measure_config(name, batch, reps):
    torch.manual_seed(0)
    cfg = MM.make_cfg("small", **CONFIGS[name])
    model = MM.MoELM(cfg).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, fused=True)
    N, d, E, k, f = batch * cfg.seq, cfg.d, cfg.n_expert, cfg.top_k, cfg.d_ff
    blk, moe = model.blocks[0], model.blocks[0].moe
    ac = lambda: torch.autocast(DEV, dtype=BF16)
    idx = torch.randint(0, cfg.vocab, (batch, cfg.seq), device=DEV)
    x = torch.randn(batch, cfg.seq, d, device=DEV, requires_grad=True)     # residual stream is fp32 in the model
    gy = torch.randn(batch, cfg.seq, d, device=DEV)

    def step():                                       # identical to scripts/throughput.py
        with ac():
            _, loss, aux, counts = model(idx, idx)
        loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
        return counts.cpu()

    def attn():
        with ac():
            y = blk.attn(blk.n1(x))
        y.backward(gy)

    def moe_layer():
        with ac():
            y, _, _ = moe(blk.n2(x))
        y.backward(gy)

    x2d = x.detach().reshape(-1, d).requires_grad_(True)
    gg = torch.rand(N, k, device=DEV)

    def router():                                     # MoE.route + the bookkeeping of MoE.forward up to the host sync
        with ac():
            s, topi, g = moe.route(x2d)
            flat = topi.reshape(-1)
            counts = torch.bincount(flat, minlength=E)
            torch.sort(flat, stable=True)
            counts.tolist()
        g.backward(gg)

    m = N * k // E                                    # balanced: every expert gets N*k/E rows (1024 at both sizes)
    xs = torch.randn(N * k, d, device=DEV, requires_grad=True)
    gys = torch.randn(N * k, d, device=DEV)

    def experts_loop_fwd():                           # copy of the expert loop in MoE.forward (moe_lb/model.py)
        ys = []
        for e in range(E):
            h = xs[e * m:(e + 1) * m] @ moe.w13[e].to(xs.dtype)
            gt, up = h.chunk(2, -1)
            ys.append((F.silu(gt) * up) @ moe.w2[e].to(xs.dtype))
        return torch.cat(ys, 0)

    def experts_bmm_fwd():                            # step 6: one batched GEMM per weight instead of E small ones
        h = torch.bmm(xs.view(E, m, d), moe.w13)
        gt, up = h.chunk(2, -1)
        return torch.bmm(F.silu(gt) * up, moe.w2).reshape(N * k, d)

    def experts_split_fwd():                          # step 6, minimal: same loop, but split/unbind instead of slicing,
        ys = []                                       # whose backward is one cat/stack instead of E full-size zero+add
        for xe, w1, w2 in zip(xs.split([m] * E), moe.w13.unbind(0), moe.w2.unbind(0)):
            h = xe @ w1.to(xs.dtype)
            gt, up = h.chunk(2, -1)
            ys.append((F.silu(gt) * up) @ w2.to(xs.dtype))
        return torch.cat(ys, 0)

    def experts():
        with ac():
            y = experts_loop_fwd()
        y.backward(gys.to(y.dtype))

    def experts_split():
        with ac():
            y = experts_split_fwd()
        y.backward(gys.to(y.dtype))

    def experts_bmm():
        with ac():
            y = experts_bmm_fwd()
        y.backward(gys.to(y.dtype))

    with torch.no_grad(), ac():                       # the batched version must compute the same thing
        a, b = experts_loop_fwd().float(), experts_bmm_fwd().float()
        bmm_err = float((a - b).abs().max() / a.abs().max())
        assert torch.equal(a, experts_split_fwd().float()), "split variant must be bit-identical to the loop"

    h_in = torch.randn(batch, cfg.seq, d, device=DEV, requires_grad=True)

    def head_loss():                                  # the last lines of MoELM.forward + backward
        with ac():
            hh = model.nf(h_in)
            logits = hh @ model.emb.weight.to(hh.dtype).t()
            loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), idx.reshape(-1))
        loss.backward()

    def optimizer():
        opt.step()

    an = analytic(cfg, batch)
    parts = dict(step=step, attn=attn, moe_layer=moe_layer, router=router, experts=experts,
                 experts_split=experts_split, experts_bmm=experts_bmm, head_loss=head_loss, optimizer=optimizer)
    res = {}
    for pname, fn in parts.items():
        if pname == "optimizer":                      # make sure every parameter has a gradient
            step(); model.zero_grad(set_to_none=False)
            for p in model.parameters():
                p.grad = torch.zeros_like(p)
        w = wall_time(fn, reps=reps if pname != "step" else max(5, reps // 4))
        busy, nk = kernel_stats(fn)
        r = dict(wall=w, busy=busy, n_kern=nk)
        if pname in an:
            r["flops"], r["bytes"] = an[pname]
        res[pname] = r
        print(f"  {name:4s} {pname:12s} wall {w*1e3:8.2f} ms   GPU busy {busy*1e3:8.2f} ms ({100*busy/w:5.1f}%)"
              f"   {nk:6.0f} kernels", flush=True)
    # dispatch/combine (+ the second norm) = whole MoE layer - router - expert loop
    mo, ro, ex = res["moe_layer"], res["router"], res["experts"]
    res["dispatch"] = dict(wall=max(mo["wall"] - ro["wall"] - ex["wall"], 0.0),
                           busy=max(mo["busy"] - ro["busy"] - ex["busy"], 0.0),
                           n_kern=max(mo["n_kern"] - ro["n_kern"] - ex["n_kern"], 0.0),
                           flops=an["dispatch"][0], bytes=an["dispatch"][1])
    pc = MM.param_counts(cfg)
    meta = dict(config=name, n_layer=cfg.n_layer, E=E, top_k=k, d_ff=f, batch=batch, tokens=N, rows_per_expert=m,
                params_total=pc["total"], params_active=pc["active"], bmm_rel_err=bmm_err)
    del model, opt
    torch.cuda.empty_cache()
    return dict(meta=meta, parts=res)


def gpu_tag():
    n = torch.cuda.get_device_name(0).lower()
    for key, tag in (("h200", "h200"), ("h100", "h100"), ("5070 ti", "rtx5070ti"), ("a100", "a100")):
        if key in n:
            return tag
    return "".join(c for c in n if c.isalnum())[:20]


def summary_md(ceil, data):
    L = []
    ce = ceil
    L.append(f"# Roofline measurements: {ce['gpu']} (torch {ce['torch']})\n")
    L.append(f"- bf16 matmul peak (measured): **{ce['matmul_bf16_flops']/1e12:.0f} TFLOP/s**")
    L.append(f"- device copy bandwidth (measured): **{ce['copy_bw']/1e9:.0f} GB/s**  "
             f"-> ridge point {ce['matmul_bf16_flops']/ce['copy_bw']:.0f} FLOP/byte")
    gk = ce.get("graph_kernel_s")
    L.append(f"- one eager PyTorch op (dispatch + launch): **{ce['eager_op_s']*1e6:.1f} us**; "
             f"bare kernel in a CUDA graph: {gk*1e6:.1f} us\n" if gk else
             f"- one eager PyTorch op (dispatch + launch): **{ce['eager_op_s']*1e6:.1f} us**\n")
    for name, d in data.items():
        m, P = d["meta"], d["parts"]
        L.append(f"## {name}: E={m['E']}, top-{m['top_k']}, d_ff={m['d_ff']}, {m['rows_per_expert']:.0f} rows/expert\n")
        L.append("| part | calls/step | wall ms | GPU-busy ms | busy % | kernels | GFLOP | FLOP/byte | TFLOP/s (wall) | % peak |")
        L.append("|---|---|---|---|---|---|---|---|---|---|")
        for p in ("attn", "router", "experts", "dispatch", "head_loss", "optimizer", "step", "experts_split",
                  "experts_bmm"):
            r = P[p]
            calls = m["n_layer"] if p in ("attn", "router", "experts", "dispatch", "experts_bmm", "experts_split") else 1
            ai = r["flops"] / r["bytes"]
            tf = r["flops"] / r["wall"] if r["wall"] > 0 else float("nan")
            L.append(f"| {p} | {calls} | {r['wall']*1e3:.2f} | {r['busy']*1e3:.2f} | "
                     f"{100*r['busy']/max(r['wall'],1e-12):.0f} | {r['n_kern']:.0f} | {r['flops']/1e9:.1f} | {ai:.0f} | "
                     f"{tf/1e12:.2f} | {100*tf/ce['matmul_bf16_flops']:.1f} |")
        parts_sum = m["n_layer"] * sum(P[p]["wall"] for p in ("attn", "router", "experts", "dispatch")) \
            + P["head_loss"]["wall"] + P["optimizer"]["wall"]
        L.append(f"\nSum of parts {parts_sum*1e3:.1f} ms vs measured step {P['step']['wall']*1e3:.1f} ms. "
                 f"Expert loop share of the step: {100*m['n_layer']*P['experts']['wall']/P['step']['wall']:.0f}%. "
                 f"Expert loop per layer: {P['experts']['wall']*1e3:.2f} ms as in the model; "
                 f"{P['experts_split']['wall']*1e3:.2f} ms with split/unbind (bit-identical output); "
                 f"{P['experts_bmm']['wall']*1e3:.2f} ms as one batched GEMM (max rel. diff {m['bmm_rel_err']:.1e}). "
                 f"Projected step with split/unbind: "
                 f"{(P['step']['wall'] - m['n_layer']*(P['experts']['wall']-P['experts_split']['wall']))*1e3:.0f} ms, "
                 f"with bmm: {(P['step']['wall'] - m['n_layer']*(P['experts']['wall']-P['experts_bmm']['wall']))*1e3:.0f} ms.\n")
    return "\n".join(L)


def cmd_measure(a):
    assert torch.cuda.is_available(), "needs a GPU"
    torch.backends.cuda.matmul.allow_tf32 = True
    tag = a.tag or gpu_tag()
    out = os.path.join(ROOT, tag)
    os.makedirs(out, exist_ok=True)
    print(f"GPU: {torch.cuda.get_device_name(0)} -> {out}")
    print("step 1: ceilings ...", flush=True)
    ce = ceilings()
    print(f"  bf16 matmul {ce['matmul_bf16_flops']/1e12:.0f} TFLOP/s, copy {ce['copy_bw']/1e9:.0f} GB/s, "
          f"eager op {ce['eager_op_s']*1e6:.1f} us, graph kernel "
          f"{(ce['graph_kernel_s'] or float('nan'))*1e6:.1f} us", flush=True)
    json.dump(ce, open(os.path.join(out, "ceilings.json"), "w"), indent=1)
    print("steps 2-3: parts of the step ...", flush=True)
    data = {c: measure_config(c, a.batch, a.reps) for c in a.configs}
    json.dump(data, open(os.path.join(out, "parts.json"), "w"), indent=1)
    md = summary_md(ce, data)
    open(os.path.join(out, "summary.md"), "w").write(md)
    print("\n" + md)


# ------------------------------------------------------------------------------------------------------- step 4
COLORS = {"attn": "#257de0", "router": "#f47230", "experts": "#00b894", "dispatch": "#f2a600",
          "head_loss": "#ee7fac", "optimizer": "#008a17", "step": "#191919", "experts_bmm": "#6a4ce2",
          "experts_split": "#ec4647", "other": "#bdbdbd"}
PLOTTED = ("attn", "router", "experts", "dispatch", "head_loss", "optimizer", "step", "experts_split", "experts_bmm")
LABELS = {"attn": "attention", "router": "router", "experts": "expert loop", "dispatch": "dispatch/combine",
          "head_loss": "LM head + loss", "optimizer": "optimizer", "step": "whole step",
          "experts_bmm": "experts as bmm (step 6)", "experts_split": "expert loop, split/unbind (step 6)",
          "other": "step minus sum of parts (host sync / launch gaps, embedding, ...)"}


def cmd_plot(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#666666", "axes.labelcolor": "#191919",
                         "xtick.color": "#666666", "ytick.color": "#666666", "axes.spines.top": False,
                         "axes.spines.right": False})
    tags = sorted(t for t in os.listdir(ROOT) if os.path.exists(os.path.join(ROOT, t, "parts.json")))
    for tag in tags:
        ce = json.load(open(os.path.join(ROOT, tag, "ceilings.json")))
        data = json.load(open(os.path.join(ROOT, tag, "parts.json")))
        peak, bw = ce["matmul_bf16_flops"], ce["copy_bw"]
        fig, (ax, bx) = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw=dict(width_ratios=[1.35, 1]))
        # roofline
        import numpy as np
        xs = np.logspace(-2, 4, 200)
        ax.plot(xs, np.minimum(peak, xs * bw), color="#191919", lw=2)
        ax.text(0.5, 0.5 * bw * 2.2, f"memory {bw/1e9:.0f} GB/s", rotation=0, color="#666666", ha="right")
        ax.text(1.2e3, peak * 1.15, f"bf16 compute {peak/1e12:.0f} TFLOP/s", color="#666666", ha="center")
        marker = {"e16": "o", "e64": "s"}
        for cname, d in data.items():
            P = d["parts"]
            for p in PLOTTED:
                r = P[p]
                if r["wall"] <= 0 or r["busy"] <= 0:
                    continue
                ai = r["flops"] / r["bytes"]
                yw, yb = r["flops"] / r["wall"], r["flops"] / r["busy"]
                ax.plot([ai, ai], [yw, yb], color=COLORS[p], lw=1, alpha=0.6, zorder=2)
                ax.scatter([ai], [yb], s=46, marker=marker[cname], facecolors="white", edgecolors=COLORS[p],
                           linewidths=1.5, zorder=3)
                ax.scatter([ai], [yw], s=46, marker=marker[cname], color=COLORS[p], edgecolors="white",
                           linewidths=1.2, zorder=4)
            # launch-overhead ceiling for the expert loop: its FLOPs if every kernel cost one eager op of host time
            r = P["experts"]
            lim = r["flops"] / (r["n_kern"] * ce["eager_op_s"])
            ax.hlines(lim, 3, 3e3, colors=COLORS["experts"], linestyles=(0, (4, 3)), lw=1)
            ax.text(3e3, lim, f"  launch limit, expert loop {cname.upper()}", va="center", fontsize=8,
                    color="#666666")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlim(0.02, 3e4)
        ax.set_ylim(1e9, peak * 3)
        ax.set_xlabel("arithmetic intensity (FLOP / byte, analytic)")
        ax.set_ylabel("achieved FLOP/s")
        ax.grid(True, which="major", color="#e6e6e6", lw=0.6)
        ax.set_title(f"{ce['gpu']}: where each part of the step sits", loc="left", fontsize=10)
        hs = [Line2D([], [], marker="o", ls="", color=COLORS[p], label=LABELS[p])
              for p in PLOTTED]
        hs += [Line2D([], [], marker="o", ls="", color="#666666", label="E=16 (circle)"),
               Line2D([], [], marker="s", ls="", color="#666666", label="E=64 (square)"),
               Line2D([], [], marker="o", ls="", markerfacecolor="white", markeredgecolor="#666666",
                      label="hollow: GPU-busy time only")]
        ax.legend(handles=hs, fontsize=7.5, loc="lower right", frameon=False, ncol=2)
        # step-time breakdown
        names = list(data)
        left = {c: 0.0 for c in names}
        for p in ("attn", "router", "experts", "dispatch", "head_loss", "optimizer", "other"):
            vals = []
            for c in names:
                P, Lr = data[c]["parts"], data[c]["meta"]["n_layer"]
                if p == "other":
                    s = Lr * sum(P[q]["wall"] for q in ("attn", "router", "experts", "dispatch")) \
                        + P["head_loss"]["wall"] + P["optimizer"]["wall"]
                    v = max(P["step"]["wall"] - s, 0.0)
                else:
                    v = P[p]["wall"] * (Lr if p in ("attn", "router", "experts", "dispatch") else 1)
                vals.append(v * 1e3)
            bx.barh(names, vals, left=[left[c] for c in names], color=COLORS[p], edgecolor="white", lw=2,
                    height=0.55, label=LABELS[p])
            for c, v in zip(names, vals):
                if v > 0.06 * max(data[n]["parts"]["step"]["wall"] * 1e3 for n in names):
                    bx.text(left[c] + v / 2, c, f"{v:.0f}", ha="center", va="center", fontsize=8, color="white")
                left[c] += v
        for c in names:
            P = data[c]["parts"]
            bx.text(left[c], c, f"  step {P['step']['wall']*1e3:.0f} ms\n  GPU busy "
                                f"{100*P['step']['busy']/P['step']['wall']:.0f}%, {P['step']['n_kern']:.0f} kernels",
                    va="center", fontsize=8, color="#191919")
        bx.set_xlim(0, max(left.values()) * 1.45)
        bx.set_xlabel("ms per training step (wall time, parts timed separately)")
        bx.set_yticks(range(len(names)), [f"E={data[c]['meta']['E']}" for c in names])
        bx.legend(fontsize=7.5, frameon=False, loc="upper right", bbox_to_anchor=(1.0, -0.13), ncol=3)
        bx.set_title("Step time by part", loc="left", fontsize=10)
        fig.tight_layout()
        path = os.path.join(ROOT, f"roofline_{tag}.png")
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print("->", path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("measure")
    m.add_argument("--configs", nargs="+", default=list(CONFIGS), choices=list(CONFIGS))
    m.add_argument("--batch", type=int, default=32)
    m.add_argument("--reps", type=int, default=20)
    m.add_argument("--tag", default="")
    sub.add_parser("plot")
    a = ap.parse_args()
    {"measure": cmd_measure, "plot": cmd_plot}[a.cmd](a)
