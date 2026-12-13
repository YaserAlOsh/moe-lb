# Roofline measurements: NVIDIA GeForce RTX 5070 Ti (torch 2.10.0+cu130)

- bf16 matmul peak (measured): **92 TFLOP/s**
- device copy bandwidth (measured): **712 GB/s**  -> ridge point 130 FLOP/byte
- one eager PyTorch op (dispatch + launch): **7.4 us**; bare kernel in a CUDA graph: 0.9 us

## e16: E=16, top-2, d_ff=512, 1024 rows/expert

| part | calls/step | wall ms | GPU-busy ms | busy % | kernels | GFLOP | FLOP/byte | TFLOP/s (wall) | % peak |
|---|---|---|---|---|---|---|---|---|---|
| attn | 6 | 2.01 | 1.59 | 79 | 105 | 34.6 | 76 | 17.24 | 18.7 |
| router | 6 | 0.97 | 0.20 | 20 | 58 | 0.3 | 12 | 0.31 | 0.3 |
| experts | 6 | 7.15 | 4.89 | 68 | 450 | 58.0 | 12 | 8.11 | 8.8 |
| dispatch | 6 | 1.16 | 0.58 | 50 | 40 | 0.0 | 0 | 0.03 | 0.0 |
| head_loss | 1 | 34.71 | 34.45 | 99 | 39 | 952.8 | 66 | 27.45 | 29.7 |
| optimizer | 1 | 4.80 | 4.87 | 101 | 6 | 1.0 | 0 | 0.20 | 0.2 |
| step | 1 | 106.81 | 81.82 | 77 | 3956 | 1511.7 | 30 | 14.15 | 15.3 |
| experts_split | 6 | 5.43 | 1.88 | 35 | 312 | 58.0 | 86 | 10.68 | 11.6 |
| experts_bmm | 6 | 1.87 | 1.74 | 93 | 22 | 58.0 | 86 | 30.99 | 33.6 |

Sum of parts 107.2 ms vs measured step 106.8 ms. Expert loop share of the step: 40%. Expert loop per layer: 7.15 ms as in the model; 5.43 ms with split/unbind (bit-identical output); 1.87 ms as one batched GEMM (max rel. diff 0.0e+00). Projected step with split/unbind: 96 ms, with bmm: 75 ms.

## e64: E=64, top-8, d_ff=128, 1024 rows/expert

| part | calls/step | wall ms | GPU-busy ms | busy % | kernels | GFLOP | FLOP/byte | TFLOP/s (wall) | % peak |
|---|---|---|---|---|---|---|---|---|---|
| attn | 6 | 1.88 | 1.28 | 68 | 105 | 34.6 | 76 | 18.40 | 19.9 |
| router | 6 | 0.97 | 0.25 | 25 | 58 | 1.2 | 26 | 1.25 | 1.4 |
| experts | 6 | 52.83 | 46.94 | 89 | 1794 | 58.0 | 2 | 1.10 | 1.2 |
| dispatch | 6 | 7.40 | 1.58 | 21 | 64 | 0.2 | 0 | 0.02 | 0.0 |
| head_loss | 1 | 34.68 | 34.41 | 99 | 39 | 952.8 | 66 | 27.48 | 29.8 |
| optimizer | 1 | 4.82 | 4.87 | 101 | 6 | 1.0 | 0 | 0.20 | 0.2 |
| step | 1 | 420.26 | 339.45 | 81 | 12038 | 1517.9 | 6 | 3.61 | 3.9 |
| experts_split | 6 | 21.23 | 4.96 | 23 | 1224 | 58.0 | 45 | 2.73 | 3.0 |
| experts_bmm | 6 | 2.87 | 2.83 | 99 | 22 | 58.0 | 45 | 20.22 | 21.9 |

Sum of parts 418.0 ms vs measured step 420.3 ms. Expert loop share of the step: 75%. Expert loop per layer: 52.83 ms as in the model; 21.23 ms with split/unbind (bit-identical output); 2.87 ms as one batched GEMM (max rel. diff 0.0e+00). Projected step with split/unbind: 231 ms, with bmm: 121 ms.
