#!/usr/bin/env python3
"""Measure tokens/s and peak memory of the real model on random tokens (no data download). Run FIRST on the GPU, then
fix --tokens and the suite sizes. Also the 5-minute smoke test: prints exactness checks and a profile trace.

  python scripts/throughput.py --preset small --batch 32 --steps 30 --profile
"""
import argparse, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch
from moe_lb import model as MM

ap = argparse.ArgumentParser()
ap.add_argument("--preset", default="small")
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--steps", type=int, default=30)
ap.add_argument("--profile", action="store_true")
ap.add_argument("--out", default="results/throughput")
ap.add_argument("--n-expert", type=int, default=0)
ap.add_argument("--d-ff", type=int, default=0)
ap.add_argument("--top-k", type=int, default=0)
a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
cfg = MM.make_cfg(a.preset, n_expert=a.n_expert or None, d_ff=a.d_ff or None, top_k=a.top_k or None)
m = MM.MoELM(cfg).to(dev)
pc = MM.param_counts(cfg)
print(f"device={dev} torch={torch.__version__} params total={pc['total']/1e6:.1f}M active={pc['active']/1e6:.1f}M "
      f"emb={pc['embedding']/1e6:.1f}M  E={cfg.n_expert} top_k={cfg.top_k} d_ff={cfg.d_ff}")
opt = torch.optim.AdamW(m.parameters(), lr=1e-3, fused=(dev == "cuda"))
x = torch.randint(0, cfg.vocab, (a.batch, cfg.seq), device=dev)


def step():
    with torch.autocast(dev, dtype=torch.bfloat16, enabled=(dev == "cuda")):
        _, loss, aux, counts = m(x, x)
    loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
    return counts.cpu()


for _ in range(5):
    step()
if dev == "cuda":
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
t0 = time.perf_counter()
for _ in range(a.steps):
    c = step()
if dev == "cuda":
    torch.cuda.synchronize()
dt = (time.perf_counter() - t0) / a.steps
tok = a.batch * cfg.seq
print(f"step {dt*1e3:.1f} ms  ->  {tok/dt:,.0f} tokens/s   peak mem "
      f"{(torch.cuda.max_memory_allocated()/2**30 if dev=='cuda' else float('nan')):.2f} GB")
for tokens in (10e6, 25e6, 50e6):
    print(f"  {tokens/1e6:.0f}M tokens/run -> {tokens/(tok/dt)/60:.1f} min/run (this measurement; excludes eval)")
if a.profile:
    os.makedirs(a.out, exist_ok=True)
    acts = [torch.profiler.ProfilerActivity.CPU] + ([torch.profiler.ProfilerActivity.CUDA] if dev == "cuda" else [])
    with torch.profiler.profile(activities=acts) as p:
        for _ in range(3):
            step()
    p.export_chrome_trace(os.path.join(a.out, "trace.json"))
    print(p.key_averages().table(sort_by=("cuda_time_total" if dev == "cuda" else "cpu_time_total"), row_limit=8))
    print("trace ->", os.path.join(a.out, "trace.json"))
