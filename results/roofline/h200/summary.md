# Roofline measurements: NVIDIA H200 (torch 2.14.1+cu130)

- bf16 matmul peak (measured): **790 TFLOP/s**
- device copy bandwidth (measured): **4276 GB/s**  -> ridge point 185 FLOP/byte
- one eager PyTorch op (dispatch + launch): **3.7 us**; bare kernel in a CUDA graph: 0.9 us

## e16: E=16, top-2, d_ff=512, 1024 rows/expert

| part | calls/step | wall ms | GPU-busy ms | busy % | kernels | GFLOP | FLOP/byte | TFLOP/s (wall) | % peak |
|---|---|---|---|---|---|---|---|---|---|
| attn | 6 | 1.44 | 0.61 | 42 | 108 | 34.6 | 76 | 24.05 | 3.0 |
| router | 6 | 0.57 | 0.20 | 34 | 57 | 0.3 | 12 | 0.53 | 0.1 |
| experts | 6 | 5.01 | 1.95 | 39 | 434 | 58.0 | 12 | 11.57 | 1.5 |
| dispatch | 6 | 0.60 | 0.38 | 63 | 47 | 0.0 | 0 | 0.06 | 0.0 |
| head_loss | 1 | 7.04 | 7.01 | 100 | 41 | 952.8 | 66 | 135.43 | 17.1 |
| optimizer | 1 | 0.57 | 0.58 | 102 | 3 | 1.0 | 0 | 1.68 | 0.2 |
| step | 1 | 70.93 | 26.50 | 37 | 3912 | 1511.7 | 30 | 21.31 | 2.7 |
| experts_split | 6 | 4.08 | 1.02 | 25 | 296 | 58.0 | 86 | 14.22 | 1.8 |
| experts_bmm | 6 | 0.41 | 0.37 | 90 | 23 | 58.0 | 86 | 141.71 | 17.9 |

Sum of parts 53.4 ms vs measured step 70.9 ms. Expert loop share of the step: 42%. Expert loop per layer: 5.01 ms as in the model; 4.08 ms with split/unbind (bit-identical output); 0.41 ms as one batched GEMM (max rel. diff 0.0e+00). Projected step with split/unbind: 65 ms, with bmm: 43 ms.

## e64: E=64, top-8, d_ff=128, 1024 rows/expert

| part | calls/step | wall ms | GPU-busy ms | busy % | kernels | GFLOP | FLOP/byte | TFLOP/s (wall) | % peak |
|---|---|---|---|---|---|---|---|---|---|
| attn | 6 | 1.43 | 0.61 | 43 | 108 | 34.6 | 76 | 24.23 | 3.1 |
| router | 6 | 0.59 | 0.23 | 38 | 57 | 1.2 | 26 | 2.06 | 0.3 |
| experts | 6 | 18.97 | 11.76 | 62 | 1730 | 58.0 | 2 | 3.06 | 0.4 |
| dispatch | 6 | 1.30 | 0.95 | 73 | 47 | 0.2 | 0 | 0.12 | 0.0 |
| head_loss | 1 | 7.04 | 7.02 | 100 | 41 | 952.8 | 66 | 135.35 | 17.1 |
| optimizer | 1 | 0.57 | 0.58 | 102 | 3 | 1.0 | 0 | 1.68 | 0.2 |
| step | 1 | 201.97 | 88.39 | 44 | 11731 | 1517.9 | 6 | 7.52 | 1.0 |
| experts_split | 6 | 14.40 | 3.36 | 23 | 1160 | 58.0 | 45 | 4.03 | 0.5 |
| experts_bmm | 6 | 0.60 | 0.58 | 95 | 25 | 58.0 | 45 | 95.94 | 12.1 |

Sum of parts 141.4 ms vs measured step 202.0 ms. Expert loop share of the step: 56%. Expert loop per layer: 18.97 ms as in the model; 14.40 ms with split/unbind (bit-identical output); 0.60 ms as one batched GEMM (max rel. diff 0.0e+00). Projected step with split/unbind: 175 ms, with bmm: 92 ms.
