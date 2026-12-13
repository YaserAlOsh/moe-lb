# Related-work check (what the sources actually say)

Read on 2026-11-11 via abstract pages / summaries; items marked (secondary) come from a third-party summary page, not the
paper itself. Re-read the PDFs before citing page-level claims.

| Source | What it claims | Training or inference? | Studies delayed/stale bias feedback, oscillation, hysteresis? |
|---|---|---|---|
| Wang et al. 2024, arXiv 2408.15664 (the method) | per-expert bias added to scores for top-k selection only, `b_i += u*sign(mean - load_i)`; better balance + PPL than aux loss | training | Update-rate ablation only (secondary: larger rates "induce late-stage oscillations", moderate best). No delay analysis. |
| Han et al. 2025, arXiv 2512.03915 "A Theoretical Framework for Auxiliary-Loss-Free Load Balancing..." (secondary) | primal-dual view; monotone Lagrangian decrease; loads converge into [L-(E-1), L+(E-1)] for u below a threshold; diminishing step u/n gives O(log N) regret in the stochastic setting | training (theory) | Assumes the load is available at each iteration (no delay). Oscillation not analysed directly; hysteresis not mentioned. |
| Shahout et al. 2025, arXiv 2510.03293 "From Score Distributions to Balance" (LASER) | inference-time, plug-and-play routing from gate-score shape + current expert load, Mixtral-8x7B / DeepSeek-MoE-16b | inference | No bias updates, no delay/oscillation. |
| Liu et al. 2026, arXiv 2602.19938 "Replicate-and-Quantize" | training-free replication/quantisation of heavy-hitter experts at inference; router unchanged | inference | No (mentions Wang et al. only as related work; its streaming experiment uses lagged load by design but does not study the lag). |
| Wu et al. 2026, "EasyBalance: Cross-Layer Load Balancing in Distributed MoE Inference" (arXiv 2608.07964, ICML 2026) | cross-layer micro-batch scheduling for expert-parallel inference, GPU idle time -40 % (as stated in abstract) | inference | No: does not address bias-based balancing. |

### Added 2026-11-26 (web search + an automated read of the abstract page and ~the first 40k characters of the HTML of each; later sections were model-extracted summaries: re-read before citing)
| Source | What it claims | Training or inference? | Studies delayed/stale bias feedback, oscillation, hysteresis? |
|---|---|---|---|
| Hou & Yurtsever 2026, arXiv 2611.09252 "Rethinking MoE Load Balancing as Feedback Control" (Umea; submitted 6 Nov 2026) | aux loss = proportional controller, loss-free bias = integral controller on the error sign; PID-Balancer family; adopts pure-integral PID(I) with one gain; OLMoE from scratch with a mid-run mixture switch and continual pretraining; comparable PPL | training | **ONE-step delay only** (router at step t uses bias u(t-1)). No stale-telemetry model. Appendix (per summary): limit cycle at the largest gains, no analytic gain bound; gains chosen empirically (1e-3 at E=16, 3e-4 at E=32, 1e-4 at E=64). No deadband/hysteresis. CLOSEST RELATED WORK. |
| Jin et al. 2026 (Qwen), arXiv 2609.39137 "ID Balancing: Stable Training of Extremely Sparse MoE via PID-Based Load Control" | loss-free = fixed-step integral controller; adds an error-scaled integral and a derivative term gated on growing imbalance; MaxVio -50% vs best baselines at 768 experts top-3; up to 69.9B params | training | No: current-step counts, bias frozen during the step; overshoot near balance discussed qualitatively only; no clipping/bound, no limit-cycle analysis. |
| Placement papers: UltraEP 2606.04101, TopoEP 2609.35481, LAER-MoE 2602.11686, LLEP 2601.17111; EPLB (SGLang docs) | re-place/replicate experts to remove stragglers under expert parallelism; EPLB uses historical statistics and can lag fast shifts | training + inference | A different mechanism (placement, not routing bias). Mention only as context. Speedups are self-reported; not verified. |

Not yet checked: arXiv 2607.24653 and 2611.15271 (cited by an earlier assistant; do NOT cite until opened).

## Consequence for the novelty statement (conservative)
* **Update 2026-11-26:** the "feedback-control view" of loss-free balancing is already published (2611.09252, 2609.39137). Our remaining gap is
  the MULTI-step delay model (limit-cycle period 2(2d+1), amplitude u g (2d+1), stability bound), the bounded delay-aware controller, and measured
  telemetry staleness. 2611.09252 models only a one-step delay. Still "in what I could find", not a proof of absence.
* None of the five sources, as far as I could read, treats the **feedback delay** of the bias loop, nor gives a
  stability bound / limit-cycle amplitude for the sign update under delay, nor uses a deadband/hysteresis or a
  delay-compensated bounded step. This is a *gap in what I could find*, not a proof of absence: do one more search
  (Google Scholar: "auxiliary-loss-free" + "delay" / "stale" / "asynchronous" / "pipeline") before writing "to our
  knowledge".
* The simple control-theory results used here (x(t+1)=x(t)-K x(t-d) stable iff K < 2 sin(pi/(2(2d+1))); Smith-predictor
  delay compensation; relay/deadband control) are textbook. The claim is the *application and measurement* in
  aux-loss-free MoE training, not new control theory.
* Honest framing: "Is the delay-aware controller just a retuned update rate?" is answered by the Pareto plot
  (`results/figs/sim_pareto.png`): a fixed-rate sign rule has one knob and slides along a settle-time vs oscillation trade-off
  curve whose position worsens with d; the delay-aware rule moves off that curve. Real-training confirmation is separate
  (see README status table).
