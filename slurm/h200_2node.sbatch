#!/bin/bash
#SBATCH --job-name=moe_2node
#SBATCH --account=<YOUR_ACCOUNT>
#SBATCH --partition=gpu
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:nvidia_h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=results/h200_2node/slurm_%j.log
# 2 NODES x 1 GPU: the telemetry (and gradient) all-reduce now crosses the node interconnect instead of NVLink.
# Same script (scripts/train_ddp.py), world size 2, so results are comparable to the single-node 2-GPU runs.
# Outputs go to results/h200_2node (never mixed with results/h200, whose run names would collide: both end in __w2).
# Resumable: a run is skipped if its summary.json exists.
#   SUITE=smoke  sbatch slurm/h200_2node.sbatch    quick check: 100 steps sync + async, prints NCCL transport (IB or sockets?)
#   SUITE=probe  sbatch slurm/h200_2node.sbatch    natural async staleness with ballast 0/64/512 (no injected lag)
#   SUITE=main   sbatch ...                         24 runs (BALLAST_MB / MIN_LAG / DHAT_ASYNC from the probe)
set -u
cd "${REPO_DIR:-$SLURM_SUBMIT_DIR}"
module load intel_h200_gpu miniconda/3   # site-specific: replace with your cluster's modules
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate ./.conda
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
SUITE=${SUITE:-main}
OUT=${OUT:-results/h200_2node}      # use a different OUT per network config (run names do not encode the network)
mkdir -p $OUT
HEAD=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)
echo "nodes: $SLURM_JOB_NODELIST   head: $HEAD"
srun --ntasks=2 bash -c 'echo "$(hostname): $(nvidia-smi -L)"' | tee $OUT/nodes.txt
srun --ntasks=1 --nodes=1 bash -c 'ibstat 2>/dev/null | grep -E "CA |Rate|State" ; ip -br addr 2>/dev/null' | tee $OUT/network.txt
pip freeze > $OUT/pip_freeze.txt
python -c "import torch;print(torch.__version__, torch.version.cuda, torch.cuda.nccl.version())" | tee $OUT/versions.txt

TOK=${TOK:-25e6}
PORT=$((29500 + SLURM_JOB_ID % 1000))
run () {   # name, args...
  local name=$1; shift
  if [ -f "$OUT/$name/summary.json" ]; then echo "skip $name"; return; fi
  srun --ntasks=2 --ntasks-per-node=1 torchrun --nnodes=2 --nproc_per_node=1 \
    --rdzv_backend=c10d --rdzv_endpoint=$HEAD:$PORT --rdzv_id=${SLURM_JOB_ID}_$name \
    scripts/train_ddp.py --tokens $TOK --out "$OUT/$name" "$@" || echo "FAILED $name"
}
DA="delayaware:umax=0.001"

if [ "$SUITE" = smoke ]; then
  export NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET      # shows whether NCCL uses InfiniBand or plain sockets
  run smoke_sync  --ctrl fixed:u=0.001 --telemetry sync  --max-steps 100 --eval-every 50 --seed 99
  run smoke_async --ctrl fixed:u=0.001 --telemetry async --max-steps 100 --eval-every 50 --seed 99
  grep -h -E "NET/(IB|Socket)|Using network" $OUT/../h200_2node/slurm_${SLURM_JOB_ID}.log | sort | uniq -c | head
  python scripts/h200_summarize.py --root $OUT; exit 0
fi
if [ "$SUITE" = probe ]; then
  for B in 0 64 512; do
    run probe_async_bal$B --ctrl fixed:u=0.001 --telemetry async --ballast-mb $B --max-steps 300 --eval-every 300 --seed 99
  done
  python scripts/h200_summarize.py --root $OUT; exit 0
fi
for S in 0 1 2; do
  run sync_fixed1e-3_s$S   --ctrl fixed:u=0.001 --telemetry sync --seed $S
  run sync_A_s$S           --ctrl $DA --telemetry sync --seed $S
  run samp16_fixed1e-3_s$S --ctrl fixed:u=0.001 --telemetry sampled --period 16 --seed $S
  run samp16_fixed3e-4_s$S --ctrl fixed:u=0.0003 --telemetry sampled --period 16 --seed $S
  run samp16_A_dh8_s$S     --ctrl $DA --d-hat 8 --telemetry sampled --period 16 --seed $S
  run samp16_A_dh0_s$S     --ctrl $DA --d-hat 0 --telemetry sampled --period 16 --seed $S
  run async_fixed1e-3_s$S  --ctrl fixed:u=0.001 --telemetry async --ballast-mb ${BALLAST_MB:-0} --min-lag ${MIN_LAG:-0} --seed $S
  run async_A_s$S          --ctrl $DA --d-hat ${DHAT_ASYNC:-1} --telemetry async --ballast-mb ${BALLAST_MB:-0} --min-lag ${MIN_LAG:-0} --seed $S
done
python scripts/h200_summarize.py --root $OUT
