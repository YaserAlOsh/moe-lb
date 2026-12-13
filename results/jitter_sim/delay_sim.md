# Variable-delay simulation (simulated plant, NOT real training)

5 seeds x 3 segments (2 distribution shifts), 1500 steps. Median steady-state MaxVio (lower is better). Every delay model DRAWS lags with mean d, but delivery is in order (a late measurement holds back the ones behind it), so the REALISED mean age is larger: see age_mean below.

|                        |   fixed rate u=1e-3 |   delay-aware (d_hat = mean d) |   ID Balancing ki=kd=1e-3 |
|:-----------------------|--------------------:|-------------------------------:|--------------------------:|
| (8, 'fixed')           |               0.108 |                          0.078 |                     0.076 |
| (8, 'jitter cv=0.5')   |               0.146 |                          0.078 |                     0.076 |
| (8, 'jitter cv=1.0')   |               0.238 |                          0.082 |                     0.077 |
| (8, 'load-dependent')  |               0.097 |                          0.078 |                     0.077 |
| (16, 'fixed')          |               0.183 |                          0.079 |                     0.077 |
| (16, 'jitter cv=0.5')  |               0.286 |                          0.081 |                     0.076 |
| (16, 'jitter cv=1.0')  |               0.58  |                          0.342 |                     0.081 |
| (16, 'load-dependent') |               0.18  |                          0.078 |                     0.077 |

## Detail

|                                                        |   ss_maxvio |   settle |   never_settled |   age_mean |   age_p95 |   age_max |
|:-------------------------------------------------------|------------:|---------:|----------------:|-----------:|----------:|----------:|
| (8, 'fixed', 'fixed rate u=1e-3')                      |       0.108 |    121   |               0 |      8     |      8    |         8 |
| (8, 'fixed', 'delay-aware (d_hat = mean d)')           |       0.078 |    118   |               0 |      8     |      8    |         8 |
| (8, 'fixed', 'ID Balancing ki=kd=1e-3')                |       0.076 |    139   |               0 |      8     |      8    |         8 |
| (8, 'jitter cv=0.5', 'fixed rate u=1e-3')              |       0.146 |    134   |               1 |     12.078 |     20.47 |        45 |
| (8, 'jitter cv=0.5', 'delay-aware (d_hat = mean d)')   |       0.078 |    123   |               0 |     12.078 |     20.47 |        45 |
| (8, 'jitter cv=0.5', 'ID Balancing ki=kd=1e-3')        |       0.076 |    133   |               0 |     12.078 |     20.47 |        45 |
| (8, 'jitter cv=1.0', 'fixed rate u=1e-3')              |       0.238 |    442   |               5 |     22.813 |     51    |        84 |
| (8, 'jitter cv=1.0', 'delay-aware (d_hat = mean d)')   |       0.082 |    143   |               0 |     22.813 |     51    |        84 |
| (8, 'jitter cv=1.0', 'ID Balancing ki=kd=1e-3')        |       0.077 |    129   |               0 |     22.813 |     51    |        84 |
| (8, 'load-dependent', 'fixed rate u=1e-3')             |       0.097 |    133   |               0 |     11.084 |     32    |        32 |
| (8, 'load-dependent', 'delay-aware (d_hat = mean d)')  |       0.078 |    127   |               0 |     10.743 |     32    |        32 |
| (8, 'load-dependent', 'ID Balancing ki=kd=1e-3')       |       0.077 |     91   |               0 |      9.624 |     32    |        32 |
| (16, 'fixed', 'fixed rate u=1e-3')                     |       0.183 |    121   |               0 |     16     |     16    |        16 |
| (16, 'fixed', 'delay-aware (d_hat = mean d)')          |       0.079 |    125   |               0 |     16     |     16    |        16 |
| (16, 'fixed', 'ID Balancing ki=kd=1e-3')               |       0.077 |    133   |               0 |     16     |     16    |        16 |
| (16, 'jitter cv=0.5', 'fixed rate u=1e-3')             |       0.286 |    481.5 |               7 |     28.067 |     45.22 |        66 |
| (16, 'jitter cv=0.5', 'delay-aware (d_hat = mean d)')  |       0.081 |    139   |               0 |     28.067 |     45.22 |        66 |
| (16, 'jitter cv=0.5', 'ID Balancing ki=kd=1e-3')       |       0.076 |    111   |               0 |     28.067 |     45.22 |        66 |
| (16, 'jitter cv=1.0', 'fixed rate u=1e-3')             |       0.58  |    nan   |              15 |     59.467 |    118.01 |       169 |
| (16, 'jitter cv=1.0', 'delay-aware (d_hat = mean d)')  |       0.342 |    436   |              12 |     59.467 |    118.01 |       169 |
| (16, 'jitter cv=1.0', 'ID Balancing ki=kd=1e-3')       |       0.081 |    145   |               0 |     59.467 |    118.01 |       169 |
| (16, 'load-dependent', 'fixed rate u=1e-3')            |       0.18  |    319   |               0 |     31.987 |     64    |        64 |
| (16, 'load-dependent', 'delay-aware (d_hat = mean d)') |       0.078 |    228   |               0 |     27.475 |     64    |        64 |
| (16, 'load-dependent', 'ID Balancing ki=kd=1e-3')      |       0.077 |    139   |               0 |     23.221 |     64    |        64 |