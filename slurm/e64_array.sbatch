#!/bin/bash
#SBATCH --job-name=moe_e64
#SBATCH --account=<YOUR_ACCOUNT>
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:nvidia_h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=results/e64/slurm_%A_%a.log
# E=64 experts (fine-grained: top-8, d_ff=128 -> same total/active params and token-slots per expert as E=16).
# SINGLE GPU per run, delay SIMULATED in software exactly as in results/main (this is a controller-vs-E question, not a
# telemetry one, so the 2-node setup is not needed). One Slurm array task = one run (bench.py --shard i/N).
#   SUITE=tune64 sbatch --array=0-19%10 slurm/e64_array.sbatch      20 runs (seed 10), then edit FIX64/DA64/PIDI64/IDBAL64
#   SUITE=main64 sbatch --array=0-32%10 slurm/e64_array.sbatch      33 runs (seeds 0-2)
#   python scripts/bench.py --collect --out results/e64                 afterwards: rebuild summary.csv
# The array size MUST equal the run count: python scripts/bench.py --suite $SUITE --dry-run | tail -1
# Resumable: a run whose summary.json exists is skipped, so failed tasks can simply be resubmitted with --array=<ids>.
set -u
cd "${REPO_DIR:-$SLURM_SUBMIT_DIR}"
module load intel_h200_gpu miniconda/3   # site-specific: replace with your cluster's modules
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate ./.conda
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
SUITE=${SUITE:?set SUITE=tune64 or main64}
OUT=${OUT:-results/e64}
N=$(python scripts/bench.py --suite $SUITE --seeds 3 --dry-run | tail -1 | awk '{print $1}')   # total runs in the suite
[ "$SLURM_ARRAY_TASK_ID" -lt "$N" ] || { echo "task $SLURM_ARRAY_TASK_ID >= $N runs, nothing to do"; exit 0; }
echo "$(hostname) $(nvidia-smi -L | head -1)  suite=$SUITE task=$SLURM_ARRAY_TASK_ID/$N"
python scripts/bench.py --suite $SUITE --seeds 3 --tokens 25e6 --out $OUT --shard $SLURM_ARRAY_TASK_ID/$N
