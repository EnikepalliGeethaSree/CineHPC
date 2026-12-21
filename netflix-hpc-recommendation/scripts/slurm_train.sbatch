#!/bin/bash
# Slurm batch job: distributed ALS training across several nodes.
#   sbatch scripts/slurm_train.sbatch                       (2 nodes x 2 ranks x 2 threads)
#   sbatch --nodes=4 scripts/slurm_train.sbatch
#SBATCH --job-name=hpc-recsys
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=2
#SBATCH --cpus-per-task=2
#SBATCH --time=00:30:00
#SBATCH --output=slurm-%j.out
#SBATCH --exclusive

set -euo pipefail
PROJECT_DIR="${PROJECT_DIR:-$SLURM_SUBMIT_DIR}"
VENV="${VENV:-/shared/venv}"
cd "$PROJECT_DIR"

# Open MPI shipped with the ParallelCluster AMIs; harmless elsewhere if the path is absent.
[ -d /opt/amazon/openmpi/bin ] && export PATH=/opt/amazon/openmpi/bin:$PATH
[ -f "$VENV/bin/activate" ] && source "$VENV/bin/activate"

export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export NUMBA_CACHE_DIR="${NUMBA_CACHE_DIR:-/tmp/numba_cache_$USER}"

echo "Job $SLURM_JOB_ID: $SLURM_NNODES nodes, $SLURM_NTASKS ranks, $SLURM_CPUS_PER_TASK threads/rank"
echo "Nodes: $SLURM_JOB_NODELIST"

if [ ! -f data/processed/ratings_split.npz ]; then
    python preprocessing/data_preprocessor.py
fi

# mpirun picks up the Slurm allocation; --bind-to none lets each rank's threads spread out.
mpirun --bind-to none -x OMP_NUM_THREADS -x NUMBA_CACHE_DIR -x PATH \
    python hpc_training/train.py --threads "$SLURM_CPUS_PER_TASK" --output-dir models

echo "Done. Models in $PROJECT_DIR/models, timings in models/run_info.json"
