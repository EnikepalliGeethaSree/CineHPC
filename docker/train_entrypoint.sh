#!/bin/sh
# Container entry point for training: preprocess (if needed) then distributed training.
set -e
cd /workspace
if [ ! -f data/processed/ratings_split.npz ]; then
    echo "Preprocessing MovieLens data..."
    python preprocessing/data_preprocessor.py
fi
echo "Training with ${MPI_PROCS} MPI ranks x ${THREADS} threads per rank"
# --bind-to none: let the threads of each rank use every core (Open MPI binds ranks to one core by default).
mpirun -np "${MPI_PROCS}" --oversubscribe --bind-to none \
    -x OMP_NUM_THREADS="${THREADS}" -x NUMBA_CACHE_DIR \
    python hpc_training/train.py --threads "${THREADS}" --output-dir models "$@"
