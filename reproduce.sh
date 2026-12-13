#!/usr/bin/env bash
# ONE command to reproduce the paper's figures and every results table from the raw benchmark files in results/.
# CPU only, no GPU.
#
#   ./reproduce.sh   ->  build/reproduce/
#     tab_*.tex, report_numbers.json   Tables I-V and every number in the text (checked against paper/tables/)
#     comm_allreduce.pdf               paper Fig. 2 (all-reduce time vs message size, 2 x H200)
#     fig_sweep.pdf                    headline result as a plot (tail MaxVio vs imposed delay, E=16 and E=64 = Table I)
#     figs/fig_spectrum.png            paper Fig. 1 (limit-cycle spectrum); only if the hist.npz archive is unpacked
#
# Seeds 0-2 only (seed 10 was the tuning seed and is excluded); runs shorter than 3051 steps (smoke tests) are dropped.
# Re-running the training itself needs a GPU and the corpora: see README.md, "Reproducing from scratch".
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python}
OUT=build/reproduce
mkdir -p "$OUT"
"$PY" scripts/report_numbers.py . "$OUT" >/dev/null
"$PY" scripts/comm_fig.py results/roofline/comm_2node.json "$OUT/comm_allreduce.pdf"
status=0
for t in paper/tables/tab_*.tex; do
  if cmp -s "$t" "$OUT/$(basename "$t")"; then echo "match   $(basename "$t")"; else echo "DIFFERS $(basename "$t")"; status=1; fi
done
if compgen -G "results/main/*/hist.npz" >/dev/null; then
  "$PY" scripts/paper_figs.py --runs results/main --out "$OUT/figs" >/dev/null
  echo "Fig. 1: $OUT/figs/fig_spectrum.png"
else
  echo "Fig. 1 skipped: needs the per-run hist.npz files from the Zenodo archive (see README)"
fi
echo "Fig. 2: $OUT/comm_allreduce.pdf    delay sweep: $OUT/fig_sweep.pdf"
exit $status
