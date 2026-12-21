#!/usr/bin/env bash
# End-to-end pipeline on one machine:
#   download data -> preprocess -> distributed training (MPI + threads) -> tests -> plots
#   ./complete_setup.sh                    # 4 MPI ranks x 2 threads
#   NP=2 THREADS=4 ./complete_setup.sh
#   SKIP_TESTS=1 ./complete_setup.sh
# Afterwards start the web app:  python app/app.py   ->  http://localhost:5000
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
PYTHON="${PYTHON:-$(command -v python3 || command -v python)}"
NP="${NP:-4}"
THREADS="${THREADS:-2}"

step() { echo; echo "=== $* ==="; }

step "1/5 Check environment"
"$PYTHON" -c "import numpy, scipy, pandas, sklearn, numba, mpi4py, flask; print('Python packages OK')" \
    || { echo "Missing packages: run  pip install -r requirements-dev.txt" >&2; exit 1; }

step "2/5 Download MovieLens (if needed)"
[ -f data/raw/ratings.csv ] && echo "data/raw already present" || "$PYTHON" scripts/download_data.py

step "3/5 Preprocess"
"$PYTHON" preprocessing/data_preprocessor.py

step "4/5 Distributed training ($NP ranks x $THREADS threads)"
NP="$NP" THREADS="$THREADS" PYTHON="$PYTHON" ./scripts/run_training_local.sh

if [ -z "${SKIP_TESTS:-}" ]; then
    step "5/5 Tests"
    "$PYTHON" -m pytest tests -q
else
    step "5/5 Tests skipped"
fi

"$PYTHON" scripts/generate_plots.py
echo
echo "Done. Start the web app:  $PYTHON app/app.py   ->  http://localhost:5000"
echo "Scaling benchmark (optional, several minutes):  $PYTHON scripts/benchmark.py"
