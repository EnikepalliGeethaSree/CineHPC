#!/usr/bin/env bash
# Multi-node training with Open MPI and a hostfile (machines reachable by password-less SSH,
# same project path and Python environment on every node - e.g. a shared NFS directory).
#   HOSTFILE=hosts.txt NP=8 THREADS=2 ./scripts/run_training_cluster.sh
# hostfile format (one line per node):   node1 slots=4
# On a Slurm cluster use scripts/slurm_train.sbatch instead.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

HOSTFILE="${HOSTFILE:?set HOSTFILE to an Open MPI hostfile}"
NP="${NP:-4}"
THREADS="${THREADS:-2}"

[ -f data/processed/ratings_split.npz ] || python3 preprocessing/data_preprocessor.py

echo "Training on $(grep -cv '^\s*#' "$HOSTFILE") hosts: $NP ranks x $THREADS threads"
mpirun --hostfile "$HOSTFILE" -np "$NP" --bind-to none --map-by node \
    -x OMP_NUM_THREADS="$THREADS" -x PATH -x LD_LIBRARY_PATH \
    python3 hpc_training/train.py --threads "$THREADS" "$@"
