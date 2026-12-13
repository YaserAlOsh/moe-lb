### Seeds per cell, would-be dropped tokens (% at capacity factor 1.25), tail MaxVio, PPL
|                                                   |   n |   drop_pct |   tail_maxvio |   fw_ppl |
|:--------------------------------------------------|----:|-----------:|--------------:|---------:|
| ('aux:alpha=0.01', 0, 'fw')                       |   3 |      2.689 |         0.203 |  145.092 |
| ('aux:alpha=0.01', 0, 'shift')                    |   3 |      2.917 |         0.235 |  165.239 |
| ('delayaware', 0, 'fw')                           |   3 |      2.361 |         0.146 |  150.729 |
| ('delayaware', 4, 'fw')                           |   3 |      3.405 |         0.198 |  149.205 |
| ('delayaware', 16, 'fw')                          |   3 |      5.002 |         0.301 |  149.847 |
| ('delayaware:smith=false', 4, 'fw')               |   3 |      3.353 |         0.216 |  149.179 |
| ('delayaware:smith=false', 16, 'fw')              |   3 |      6.52  |         0.435 |  151.406 |
| ('delayaware:umax=0.0003', 16, 'fw')              |   3 |     15.291 |         0.244 |  144.964 |
| ('delayaware:umax=0.001', 0, 'fw')                |   3 |      6.22  |         0.15  |  145.707 |
| ('delayaware:umax=0.001', 0, 'shift')             |   3 |      6.355 |         0.15  |  159.989 |
| ('delayaware:umax=0.001', 4, 'fw')                |   3 |      6.415 |         0.156 |  147.247 |
| ('delayaware:umax=0.001', 16, 'fw')               |   3 |      7.662 |         0.201 |  142.047 |
| ('delayaware:umax=0.001', 16, 'shift')            |   3 |      7.842 |         0.209 |  160.838 |
| ('delayaware:umax=0.001,eta=0.25', 0, 'fw')       |   3 |      6.223 |         0.152 |  144.65  |
| ('delayaware:umax=0.001,eta=0.25', 4, 'fw')       |   3 |      6.265 |         0.156 |  145.103 |
| ('delayaware:umax=0.001,eta=0.25', 16, 'fw')      |   3 |      7.888 |         0.22  |  144.52  |
| ('delayaware:umax=0.001,eta=0.9', 16, 'fw')       |   3 |      7.35  |         0.18  |  144.794 |
| ('delayaware:umax=0.001,hi=0.0,lo=0.0', 16, 'fw') |   3 |      7.723 |         0.191 |  144.89  |
| ('delayaware:umax=0.003', 16, 'fw')               |   3 |      5.438 |         0.238 |  148.503 |
| ('fixed:u=0.0003', 0, 'shift')                    |   3 |     16.332 |         0.326 |  162.99  |
| ('fixed:u=0.0003', 4, 'fw')                       |   3 |     15.058 |         0.226 |  145.313 |
| ('fixed:u=0.0003', 16, 'fw')                      |   3 |     14.886 |         0.25  |  145.719 |
| ('fixed:u=0.0003', 16, 'shift')                   |   3 |     16.463 |         0.307 |  161.046 |
| ('fixed:u=0.001', 0, 'fw')                        |   3 |      6.039 |         0.157 |  145.464 |
| ('fixed:u=0.001', 0, 'shift')                     |   3 |      6.34  |         0.154 |  161.203 |
| ('fixed:u=0.001', 4, 'fw')                        |   3 |      6.44  |         0.159 |  146.388 |
| ('fixed:u=0.001', 16, 'fw')                       |   3 |      8.144 |         0.281 |  143.993 |
| ('fixed:u=0.001', 16, 'shift')                    |   3 |      7.853 |         0.273 |  161.57  |
| ('fixed:u=0.003', 16, 'fw')                       |   3 |      8.28  |         0.711 |  149.482 |
| ('fixed:u=0.01', 16, 'fw')                        |   3 |     27.068 |         3.215 |  165.721 |

Cells with n < 3 seeds: none

### Step time per cell (ms). suspect = spread > 10 ms across seeds (GPU shared/contended?)
|                                                   |   mean |   std |   min |   max | suspect   |
|:--------------------------------------------------|-------:|------:|------:|------:|:----------|
| ('aux:alpha=0.01', 0, 'fw')                       |  181.4 |  15.6 | 163.4 | 191   | True      |
| ('aux:alpha=0.01', 0, 'shift')                    |  103   |   0.5 | 102.5 | 103.5 | False     |
| ('delayaware', 0, 'fw')                           |  185.6 |   0.1 | 185.4 | 185.7 | False     |
| ('delayaware', 4, 'fw')                           |  159.5 |   0.6 | 158.8 | 160   | False     |
| ('delayaware', 16, 'fw')                          |  157.5 |   1.2 | 156.7 | 158.9 | False     |
| ('delayaware:smith=false', 4, 'fw')               |  159.4 |   3.3 | 157   | 163.2 | False     |
| ('delayaware:smith=false', 16, 'fw')              |  159.1 |   1.8 | 157.9 | 161.2 | False     |
| ('delayaware:umax=0.0003', 16, 'fw')              |  119.8 |  32   | 101.2 | 156.8 | True      |
| ('delayaware:umax=0.001', 0, 'fw')                |  120.4 |  33.9 | 100.7 | 159.6 | True      |
| ('delayaware:umax=0.001', 0, 'shift')             |  102.1 |   0.6 | 101.6 | 102.8 | False     |
| ('delayaware:umax=0.001', 4, 'fw')                |  102.3 |   0.9 | 101.5 | 103.4 | False     |
| ('delayaware:umax=0.001', 16, 'fw')               |  102.2 |   0.7 | 101.6 | 103   | False     |
| ('delayaware:umax=0.001', 16, 'shift')            |  101.7 |   0.1 | 101.6 | 101.8 | False     |
| ('delayaware:umax=0.001,eta=0.25', 0, 'fw')       |  114.4 |  22.5 | 100.7 | 140.4 | True      |
| ('delayaware:umax=0.001,eta=0.25', 4, 'fw')       |  102.4 |   1.6 | 101.1 | 104.2 | False     |
| ('delayaware:umax=0.001,eta=0.25', 16, 'fw')      |  102   |   0.9 | 101.4 | 103   | False     |
| ('delayaware:umax=0.001,eta=0.9', 16, 'fw')       |  120.1 |  30.2 | 101.9 | 154.9 | True      |
| ('delayaware:umax=0.001,hi=0.0,lo=0.0', 16, 'fw') |  119.9 |  28.6 | 101.8 | 152.8 | True      |
| ('delayaware:umax=0.003', 16, 'fw')               |  119.8 |  30.7 | 101.7 | 155.2 | True      |
| ('fixed:u=0.0003', 0, 'shift')                    |  101   |   0.4 | 100.5 | 101.2 | False     |
| ('fixed:u=0.0003', 4, 'fw')                       |  161.5 |   4.3 | 156.6 | 164.8 | False     |
| ('fixed:u=0.0003', 16, 'fw')                      |  156.4 |   1   | 155.3 | 157.3 | False     |
| ('fixed:u=0.0003', 16, 'shift')                   |  101.5 |   0.5 | 101   | 102   | False     |
| ('fixed:u=0.001', 0, 'fw')                        |  186.2 |   4.6 | 183.4 | 191.5 | False     |
| ('fixed:u=0.001', 0, 'shift')                     |  101.3 |   0.3 | 101   | 101.5 | False     |
| ('fixed:u=0.001', 4, 'fw')                        |  145.3 |  24.8 | 117.1 | 163.4 | True      |
| ('fixed:u=0.001', 16, 'fw')                       |  155.7 |   1   | 155.1 | 156.8 | False     |
| ('fixed:u=0.001', 16, 'shift')                    |  101.2 |   0.5 | 100.8 | 101.7 | False     |
| ('fixed:u=0.003', 16, 'fw')                       |  122.1 |  32.9 | 101.1 | 159.9 | True      |
| ('fixed:u=0.01', 16, 'fw')                        |  120.7 |  32.7 | 100.1 | 158.4 | True      |

Clean comparison only within one schedule/session: shift-suite runs are 100.5-103.5 ms; fw-suite runs span 100-191 ms, so do NOT compare step time across them.
