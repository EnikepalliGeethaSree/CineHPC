#!/usr/bin/env bash
# Create a Python virtual environment with everything needed (app + training + tests).
#   ./scripts/setup_environment.sh            # Linux / macOS / Git Bash on Windows
# MPI itself must be installed separately: scripts/install_mpi.sh (Linux/macOS) or
# Microsoft MPI on Windows.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

PYTHON="${PYTHON:-$(command -v python3 || command -v python)}"
"$PYTHON" - <<'PY'
import sys
if sys.version_info < (3, 11):
    sys.exit(f"Python 3.11+ is required (found {sys.version.split()[0]})")
PY

if [ ! -d venv ] || [ ! -e venv/pyvenv.cfg ]; then
    "$PYTHON" -m venv venv
fi
if [ -f venv/Scripts/activate ]; then . venv/Scripts/activate; else . venv/bin/activate; fi

python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt

if command -v mpiexec >/dev/null 2>&1 || command -v mpirun >/dev/null 2>&1; then
    echo "MPI launcher found."
else
    echo "WARNING: no MPI launcher found - install MPI (scripts/install_mpi.sh or Microsoft MPI on Windows)."
fi
python -c "import numba, mpi4py, flask; print('numba', numba.__version__, '| mpi4py', mpi4py.__version__, '| flask OK')"
echo "Environment ready. Activate it with:  source venv/bin/activate   (Windows: venv\\Scripts\\activate)"
