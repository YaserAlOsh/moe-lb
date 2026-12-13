# Stability rationale for the bias controller (what is derived, what is verified, what is only observed)

## Loop model
Per layer, bias `b in R^E` (selection only), relative load error `r_i = E*load_i - 1`.
* Plant (local linearisation): `r(t) = r* + g (b(t) - mean b)`, `g = d r / d b > 0` ("how much load an expert gains per unit
  of bias"). `g` is measured, not assumed: `sim.estimate_gain` (simulator) and `MoE.probe_gain` (real model, on the cached
  scores of the current batch, no extra forward pass). In the simulator g ~ 10 (score noise 0.15); in the real model it
  depends on the router's score spread and changes during training, which is why the delay-aware rule re-estimates it
  every `--gain-every` steps.
* Sensor: the controller sees `y(t) = r(t - d)`; `d = 0` means "the load of the step just finished is used for the next
  step" (the standard DeepSeek setup).

## Results (V = verified by test in `tests/test_controllers.py`; O = observed in simulation/training only)
1. **Sign rule (fixed rate) has no gain, only an amplitude.** Scalar noise-free loop `x(t+1) = x(t) - u g sign(x(t-d))`
   settles into a limit cycle with **peak-to-peak `u g (2d+1)` and period `2(2d+1)` steps** (V, d in {0,1,4,16}, exact to 2 %).
   Both grow with the delay; the only remedy within the rule is a smaller `u`, which slows the response proportionally
   (settling time of a large error `~ |r0| / (u g)`).  So *retuning u slides along one trade-off curve*: amplitude x
   speed is fixed by `g (2d+1)`.
2. **Linear rule stability bound.** `x(t+1) = x(t) - K x(t-d)` is asymptotically stable iff `0 < K < 2 sin(pi / (2(2d+1)))`
   (V by root locus: spectral radius <1 at 0.97 Kmax, >1 at 1.03 Kmax; Kmax = 2, 1, 0.35, 0.095 for d = 0, 1, 4, 16).
   Without compensation the usable gain falls roughly as `pi/(2d+1)`.
3. **Delay compensation (Smith-style).** Adding the predicted effect of the last d own increments to the delayed
   measurement removes the delay from the loop when `g_hat = g`: the loop becomes `x(t+1) = (1-K) x(t)`, stable for
   `0 < K < 2` at any d (V: converges at K = 1.8 for d = 1, 4, 16 where the uncompensated bound is 1, 0.35, 0.095).
   Robustness: true loop gain is `K_nom g / g_hat`, so the rule tolerates under-estimating g down to `g_hat/g > eta`
   (V for g_hat/g in {0.7, 1, 2} with eta = 0.5). A wrong assumed delay is NOT covered: in simulation `d_hat = d/2` is
   clearly worse than `d_hat = d` (O), so d must be known or measured (in training it is the pipeline lag).
4. **Gain scheduling without compensation.** `K = eta * 2 sin(pi/(2(2 d_hat+1)))` is stable (V, eta = 0.6, d in {0,4,16}).
   Using the d=0 gain on a delayed plant diverges (V; and `bounded`/`delay-blind` variants fail in the sweep, O).
5. **Bounded step** `|dB| <= umax` caps the per-step load change at `g * umax`, so a shift cannot cause an overshoot larger
   than that per step. Global stability of the saturated loop is NOT proved here; only observed (O).
6. **Hysteresis deadband.** An expert starts to move when `|r_hat| > hi` and stops when `< lo`. `hi` must exceed the
   sampling-noise floor of the load estimate, `sqrt((E-1)/(N k))` per step (N tokens, top-k): 4.3 % for E=16, N=4096, k=2, matching the simulator (O).
   Effect (O): lower bias jitter and fewer sign flips at the same steady-state error; see `results/figs/tables.md`.

## What is NOT claimed
* No proof for the stochastic, nonlinear (top-k) plant; the model is local and `g` varies across layers and training time.
* The simulator plant (Gaussian score noise around fixed popularity) is a simplification; whether the same ranking holds in
  real training is exactly what the GPU suites test. Treat the simulator as a design tool, not as evidence for the paper's
  main claim.

## Real-training findings (RTX 5070 Ti, 25M tokens, seeds 0-2)
* Limit cycle confirmed: for fixed u=1e-3 at delay 16 the bias-increment spectrum peaks at periods 66.3/66.3/69.3 (predicted 66).
* Real load error is autocorrelated and 4-7x the i.i.d. noise level; local gain estimate varies about 60x (1-61).
* With bound 5e-3 the controller saturated (about 35% of steps) and lost to the fixed rate; bound 1e-3 fixes it.
* Simulator (i.i.d. noise) over-predicted the benefit; see results/sim_T1024 for the noisier sweep.
