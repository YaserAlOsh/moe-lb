#!/bin/bash
#SBATCH --job-name=roofline
#SBATCH --account=<YOUR_ACCOUNT>
#SBATCH --partition=gpu
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:nvidia_h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=results/roofline/slurm_%j.log
# docs/roofline.md steps 1-5 on the cluster, one short job (expected ~10 min):
#   (a) all-reduce sweep 256 B ... 512 MB across the 2 nodes (same layout as slurm/h200_2node.sbatch)
#   (b) roofline.py measure on one H200 (ceilings + parts of the step, E=16 and E=64)
# Then copy results/roofline/ back and run the two plot commands locally (see the end of this file).
#   sbatch slurm/roofline_h200.sbatch
set -u
cd "${REPO_DIR:-$SLURM_SUBMIT_DIR}"
module load intel_h200_gpu miniconda/3   # site-specific: replace with your cluster's modules
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate ./.conda
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
mkdir -p results/roofline
HEAD=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)
PORT=$((29500 + SLURM_JOB_ID % 1000))
echo "nodes: $SLURM_JOB_NODELIST   head: $HEAD"

# (a) inter-node all-reduce; NCCL_DEBUG shows that the transport is NET/IB (RoCE), as in the training runs
export NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=NET
srun --ntasks=2 --ntasks-per-node=1 torchrun --nnodes=2 --nproc_per_node=1 \
  --rdzv_backend=c10d --rdzv_endpoint=$HEAD:$PORT --rdzv_id=${SLURM_JOB_ID}_comm \
  scripts/comm_bench.py measure --out results/roofline/comm_2node.json --label "2 nodes x 1 H200 (RoCE)" \
  || echo "FAILED comm_bench"
unset NCCL_DEBUG NCCL_DEBUG_SUBSYS

# (b) single-GPU roofline on the head node
srun --ntasks=1 --nodes=1 python scripts/roofline.py measure || echo "FAILED roofline"

# locally, after copying results/roofline/ back:
#   python scripts/roofline.py plot
#   python scripts/comm_bench.py plot results/roofline/comm_2node.json
