# Roofline analysis of the training step

Goal: show where each part of a training step is bound (compute, memory bandwidth, kernel-launch latency or network) on
the RTX 5070 Ti and the H200, and explain two observations: (1) E=64 (top-8, d_ff 128) is about 4x slower per step than
E=16 at the same parameter count and roughly the same FLOPs; (2) the natural telemetry delay on two H200 nodes is only
0-1 steps.

## Method
- **Ceilings measured, not taken from spec sheets** (`scripts/roofline.py measure`): a bf16 matmul sweep for peak
  FLOP/s, a large device-to-device copy for bandwidth, and the time of one eager PyTorch op and of a bare kernel in a CUDA
  graph for launch overhead.
- **Each part of the step timed separately** (attention, router, expert loop, dispatch, LM head + loss, optimizer;
  forward + backward, bf16 autocast, real modules). Wall time vs GPU-busy time from `torch.profiler` separates host- or
  launch-bound parts from GPU-bound ones. The sum of the parts matches the measured step within 1% (107 / 420 ms).
- FLOPs and bytes per part are analytic, from tensor shapes (an estimate: ignores cache reuse and fusion).
- **Communication roofline** (`scripts/comm_bench.py`, `slurm/roofline_h200.sbatch`): NCCL all-reduce time for 256 B to
  512 MB on 2 nodes x 1 H200 over RoCE, fitted with time = alpha + bytes / beta. The telemetry message (6 layers x E
  floats, 384 B at E=16) and the gradients (~318 MB, fp32) are marked.

## Results
| | RTX 5070 Ti | H200 |
|---|---|---|
| bf16 matmul peak (measured) | 92 TFLOP/s | 790 TFLOP/s |
| copy bandwidth (measured) | 712 GB/s | 4276 GB/s |
| one eager op | 7.4 us | 3.7 us |

All-reduce on 2 H200 nodes: alpha = 29.0 us, beta = 16.04 GB/s (`results/roofline/comm_2node.json`).

1. **E=64 is slow because of the expert loop's backward pass, and it is memory-bound, not launch-bound.** About 89% of
   the expert-loop GPU time is `fill_` + `add_`: the autograd of `xs[a:b]`, `w13[e]`, `w2[e]` writes a zero-filled
   gradient of the full tensor per expert and accumulates it, so traffic grows with E at a fixed parameter count. The
   GEMMs are about 6% of the time.
2. Two benchmark-only variants (not applied to the training code used for the results): `split`/`unbind` instead of
   indexing (bit-identical output; expert GPU time 47 -> 5 ms/layer, but then launch-bound), and one `torch.bmm` over
   padded `[E, 1024, d]` blocks (2.9 ms/layer, 99% busy).
3. At E=16 the largest single part is the LM head + loss (35 of 107 ms): 8192 x 50304 logits cast to fp32.
4. The whole step reaches 15% (E=16) / 4% (E=64) of bf16 peak.
5. The telemetry all-reduce is deep in the latency regime (tens of microseconds), far below one step (~63 ms), which is
   why the natural staleness is 0-1 steps.

Full tables: `results/roofline/rtx5070ti/summary.md`, `results/roofline/h200/summary.md`; plots
`results/roofline/*.png`.
