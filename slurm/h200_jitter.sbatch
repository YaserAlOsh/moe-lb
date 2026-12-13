#!/bin/bash
#SBATCH --job-name=moe_jitter
#SBATCH --account=<YOUR_ACCOUNT>
#SBATCH --partition=gpu
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:nvidia_h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --exclude=<nodes-with-a-different-NIC-layout>
#SBATCH --output=results/h200_jitter/slurm_%j.log
# VARIABLE telemetry delay on 2 nodes x 1 H200 (same layout and settings as slurm/h200_2node.sbatch, async lag 8 + 64 MB
# ballast), but the lag of each measurement is drawn by moe_lb/delay.py with MEAN 8 steps:
#   jitter  = random lag (lognormal, cv 0.5);   loaddep = lag grows with the global imbalance.
# Results go to results/h200_jitter (compare with results/h200_2node, constant lag 8). Resumable.
#   SUITE=smoke sbatch slurm/h200_jitter.sbatch   ~5 min: 100-step runs; CHECK bias_divergence_across_ranks == 0
#   SUITE=main  sbatch slurm/h200_jitter.sbatch   21 runs x ~4 min: 3 controllers x {jitter, loaddep} x 3 seeds
#                                                 + ID Balancing at constant lag 8 (never run on the H200s before)
set -u
cd "${REPO_DIR:-$SLURM_SUBMIT_DIR}"
module load intel_h200_gpu miniconda/3   # site-specific: replace with your cluster's modules
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate ./.conda
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
# Multi-node RoCE: pin NCCL to one NIC/GID or the two nodes pick mismatched GIDs -> ibv_modify_qp EINVAL (docs/multinode_telemetry.md).
# Some nodes have a different NIC layout, so it is excluded above.
export NCCL_IB_HCA=${NCCL_IB_HCA:-mlx5_0} NCCL_IB_GID_INDEX=${NCCL_IB_GID_INDEX:-5}
SUITE=${SUITE:-main}
OUT=${OUT:-results/h200_jitter}
mkdir -p $OUT
HEAD=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)
echo "nodes: $SLURM_JOB_NODELIST   head: $HEAD"
TOK=${TOK:-25e6}
PORT=$((29500 + SLURM_JOB_ID % 1000))
run () {   # name, args...
  local name=$1; shift
  if [ -f "$OUT/$name/summary.json" ]; then echo "skip $name"; return; fi
  srun --ntasks=2 --ntasks-per-node=1 torchrun --nnodes=2 --nproc_per_node=1 \
    --rdzv_backend=c10d --rdzv_endpoint=$HEAD:$PORT --rdzv_id=${SLURM_JOB_ID}_$name \
    scripts/train_ddp.py --tokens $TOK --out "$OUT/$name" --telemetry async --min-lag 8 --ballast-mb 64 "$@" \
    || echo "FAILED $name"
}
FIX="fixed:u=0.001"; DA="delayaware:umax=0.001"; ID="idbal:ki=0.001,kd=0.001"

if [ "$SUITE" = smoke ]; then
  for M in jitter loaddep; do
    run smoke_$M --ctrl $DA --d-hat 8 --delay-mode $M --max-steps 100 --eval-every 100 --seed 99
  done
  python - <<'EOF'
import json, glob
for p in sorted(glob.glob("results/h200_jitter/smoke_*/summary.json")):
    s = json.load(open(p))
    print(p, {k: s.get(k) for k in ("delay_mode", "staleness_mean", "staleness_p95", "staleness_max", "n_updates",
                                    "n_discarded", "bias_divergence_across_ranks", "step_ms")})
EOF
  exit 0
fi
for S in 0 1 2; do
  for M in jitter loaddep; do
    run async_fixed1e-3_${M}_s$S --ctrl $FIX --delay-mode $M --seed $S
    run async_A_${M}_s$S         --ctrl $DA --d-hat 8 --delay-mode $M --seed $S
    run async_idbal_${M}_s$S     --ctrl $ID --delay-mode $M --seed $S
  done
  run async_idbal_s$S --ctrl $ID --seed $S                     # constant lag 8 baseline for ID Balancing
done
python scripts/h200_summarize.py --root $OUT
