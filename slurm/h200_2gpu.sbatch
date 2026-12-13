#!/bin/bash
#SBATCH --job-name=moe_h200_2gpu
#SBATCH --output=results/h200/slurm_%j.log
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --account=<YOUR_ACCOUNT>
#SBATCH --partition=gpu
#SBATCH --gres=gpu:nvidia_h200:2
#SBATCH --time=08:00:00
# Resumable: a run is skipped if its summary.json exists. Resubmit after a timeout.
# Usage: sbatch slurm/h200_2gpu.sbatch            (SUITE=main default)
#        SUITE=probe sbatch slurm/h200_2gpu.sbatch (30-step smoke + staleness probe, ~10 min; run this first)
set -u
cd "${SLURM_SUBMIT_DIR:-.}"
module load intel_h200_gpu miniconda/3   # site-specific: replace with your cluster's modules
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate ./.conda
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
SUITE=${SUITE:-main}
OUT=${OUT:-results/h200}            # SEPARATE from results/main (RTX 5070 Ti). Override per experiment.
NGPU=${NGPU:-2}                     # ranks on this node. For NGPU=4/8 ALSO pass --gres=gpu:nvidia_h200:$NGPU to sbatch (SBATCH lines cannot read variables).
                                    # The global batch (32) must be divisible by NGPU (2, 4, 8 are fine).
mkdir -p $OUT
nvidia-smi; nvidia-smi topo -m | tee $OUT/topology.txt
pip freeze > $OUT/pip_freeze.txt; python -c "import torch;print(torch.__version__, torch.version.cuda, torch.cuda.nccl.version())" | tee $OUT/versions.txt

TOK=${TOK:-25e6}
run () {   # name, args...
  local name=$1; shift
  if [ -f "$OUT/$name/summary.json" ]; then echo "skip $name"; return; fi
  torchrun --standalone --nproc_per_node=$NGPU scripts/train_ddp.py --tokens $TOK --out "$OUT/$name" "$@" || echo "FAILED $name"
}
DA="delayaware:umax=0.001"
if [ "$SUITE" = probe ]; then
  # tiny smoke + what staleness does async naturally give on this node (with/without ballast)?
  for B in 0 64 512; do
    run probe_async_bal$B --ctrl fixed:u=0.001 --telemetry async --ballast-mb $B --max-steps 300 --eval-every 300 --seed 99
  done
  python scripts/h200_summarize.py --root $OUT; exit 0
fi
for S in 0 1 2; do
  # baseline: blocking all-reduce (staleness 0)
  run sync_fixed1e-3_s$S   --ctrl fixed:u=0.001 --telemetry sync --seed $S
  run sync_A_s$S           --ctrl $DA --telemetry sync --seed $S
  # sampled telemetry, period 16 (staleness sawtooth 0..15, mean 7.5)
  run samp16_fixed1e-3_s$S --ctrl fixed:u=0.001 --telemetry sampled --period 16 --seed $S
  run samp16_fixed3e-4_s$S --ctrl fixed:u=0.0003 --telemetry sampled --period 16 --seed $S
  run samp16_A_dh8_s$S     --ctrl $DA --d-hat 8 --telemetry sampled --period 16 --seed $S
  run samp16_A_dh0_s$S     --ctrl $DA --d-hat 0 --telemetry sampled --period 16 --seed $S   # delay-blind ablation
  # async with REAL measured staleness; BALLAST_MB / DHAT_ASYNC come from the probe (edit after looking at it)
  run async_fixed1e-3_s$S  --ctrl fixed:u=0.001 --telemetry async --ballast-mb ${BALLAST_MB:-0} --min-lag ${MIN_LAG:-0} --seed $S
  run async_A_s$S          --ctrl $DA --d-hat ${DHAT_ASYNC:-1} --telemetry async --ballast-mb ${BALLAST_MB:-0} --min-lag ${MIN_LAG:-0} --seed $S
done
python scripts/h200_summarize.py --root $OUT
