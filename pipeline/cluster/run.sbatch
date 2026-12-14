#!/bin/bash -l
# Slurm script. Submitted from the root of the run repository:
#   sbatch run.sbatch <HF model ID> <GPUs> --batch <name> [--limit N]
# GPU type, count, CPUs, memory and time are overridden per model at submission.
#SBATCH -D ./
#SBATCH -o ./logs/slurm.out.%j
#SBATCH -e ./logs/slurm.err.%j
#SBATCH -J fd-run
#SBATCH --time=0-04:00:00
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --partition="gpu1"
#SBATCH --gres=gpu:h200:1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=250000
#SBATCH --threads-per-core=1
#SBATCH --mail-type=none
set -euo pipefail

model="${1:?Pass the Hugging Face model ID}"
tp="${2:-1}"
shift 2 || shift $#
project="${SLURM_SUBMIT_DIR:-$PWD}"
: "${CONTAINER:?Set CONTAINER to the vLLM .sif}"

module purge && module load apptainer/1.4.1

# Weights come from the pre-filled cache only; no download inside a job.
export HF_HOME="/dais/fs/scratch/${USER}/hf_cache"
export HF_HUB_OFFLINE=1

# vLLM runs multi-GPU in one process: apptainer exec directly, not through srun.
apptainer exec --nv \
    --bind "$project:$project" \
    --bind /dais/fs/scratch:/dais/fs/scratch \
    --env HF_HOME="$HF_HOME" \
    --env HF_HUB_OFFLINE=1 \
    --env CODE_COMMIT="${CODE_COMMIT:-unknown}" \
    "$CONTAINER" \
    python3 run.py --model "$model" --tp "$tp" --out "${OUT_ROOT:-results}" "$@"
