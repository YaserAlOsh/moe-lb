# Novelty statement

**Gap.** Auxiliary-loss-free load balancing (Wang et al. 2024; DeepSeek-V3) moves a per-expert routing bias by a fixed
step against the sign of each expert's load error. This is a feedback loop. In distributed training the per-expert loads
must be summed across GPUs, so the controller may act on a measurement that is several steps old. The two closest
works treat the update as a controller but assume current or one-step-old loads: Hou & Yurtsever (arXiv 2611.09252,
PID(I)) and Jin et al. (arXiv 2609.39137, ID Balancing). Neither gives a gain bound as a function of delay or bounds the
step. The control view itself is therefore **not** our claim.

**What is new here.**
1. **A delayed-loop model of the bias update.** With a d-step delay the fixed-rate sign rule enters a limit cycle of
   period 2(2d+1) and peak-to-peak amplitude u*g*(2d+1); a linear rule is stable only for K < 2 sin(pi/(2(2d+1))). We
   observe the predicted period in real training (spectrum peak about 66 steps at d=16).
2. **A delay-aware bounded-step controller**: delay-scaled gain, Smith-style compensation, hysteresis deadband and a
   bounded step (`moe_lb/controllers.py`, `DelayAware`).
3. **An equal-token comparison** (25M tokens, 3 seeds, 79.5M-parameter / 30.0M-active MoE) against the fixed rate,
   PID(I) and ID Balancing, at imposed delays 0/4/16, with distribution shift, with variable delay, with 64 fine-grained
   experts, and with real telemetry on two H200 nodes.
4. **A measurement of natural telemetry staleness and a roofline analysis** of the step and of the telemetry all-reduce.

**What the results support (and what they do not).**
- At an imposed 16-step delay the delay-aware rule lowers tail MaxVio from 0.281 to 0.201 versus the DeepSeek fixed
  rate, on every seed, with no perplexity cost; with an 8-step lag on two H200 nodes, 0.187 to 0.159.
- It is **not** the best controller: ID Balancing balances better at long and variable delay (0.170 at d=16).
- With no delay the bias controllers are within about 0.01 of each other; retuning the fixed rate only moves along one
  trade-off curve and does not fix d=16.
- The natural staleness we measured on two H200 nodes was only 0-1 steps, so larger delays are imposed in software.

The individual control components are classical; the contribution is the delay analysis for this loop, the bounded
delay-aware rule and the measurements. Limitations are listed in the paper (Section "Limitations and Conclusion") and in
`README.md`.
