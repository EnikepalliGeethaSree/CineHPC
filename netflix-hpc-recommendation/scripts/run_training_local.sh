#!/usr/bin/env bash
# Train on this machine with MPI + threads.
#   ./scripts/run_training_local.sh                 # 4 ranks x 2 threads
#   NP=2 THREADS=4 ./scripts/run_training_local.sh
#   BACKEND=numpy NP=1 ./scripts/run_training_local.sh   # serial reference
# Works with Open MPI / MPICH (mpirun) and Microsoft MPI (mpiexec, e.g. in Git Bash).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

NP="${NP:-4}"
THREADS="${THREADS:-2}"
BACKEND="${BACKEND:-numba}"
PYTHON="${PYTHON:-$(command -v python3 || command -v python)}"

if [ ! -f data/raw/ratings.csv ]; then
    "$PYTHON" scripts/download_data.py
fi
if [ ! -f data/processed/ratings_split.npz ]; then
    "$PYTHON" preprocessing/data_preprocessor.py
fi

export OMP_NUM_THREADS="$THREADS"
if command -v mpirun >/dev/null 2>&1 && mpirun --version 2>&1 | grep -qi "open mpi\|openrte"; then
    LAUNCH=(mpirun -np "$NP" --oversubscribe --bind-to none -x OMP_NUM_THREADS)
elif command -v mpiexec >/dev/null 2>&1; then
    LAUNCH=(mpiexec -n "$NP")
elif command -v mpirun >/dev/null 2>&1; then
    LAUNCH=(mpirun -np "$NP")
else
    echo "No MPI launcher found - running a single process." >&2
    LAUNCH=()
fi

echo "Training: $NP MPI ranks x $THREADS threads ($BACKEND backend)"
"${LAUNCH[@]}" "$PYTHON" hpc_training/train.py --threads "$THREADS" --backend "$BACKEND" "$@"

echo
echo "Models, metrics.json, training_history.json and run_info.json are in models/"
echo "Start the web app:  $PYTHON app/app.py   ->  http://localhost:5000"
