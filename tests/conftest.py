import os
import shutil
import sys

for _var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import pytest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

MODEL_DIR = os.environ.get("MODEL_DIR", os.path.join(PROJECT_ROOT, "models"))
PROCESSED_DIR = os.path.join(PROJECT_ROOT, "data", "processed")


def models_available() -> bool:
    return all(os.path.exists(os.path.join(MODEL_DIR, f))
               for f in ("metadata.json", "hybrid_model.pkl", "interactions.npz", "embeddings/user_embeddings.npy"))


def processed_data_available() -> bool:
    return os.path.exists(os.path.join(PROCESSED_DIR, "ratings_split.npz"))


def mpi_launcher():
    """Return the MPI launcher command available on this machine, or None."""
    for name in ("mpiexec", "mpirun"):
        path = shutil.which(name)
        if path:
            return path
    return None


requires_models = pytest.mark.skipif(not models_available(), reason="trained models not found (run hpc_training/train.py)")
requires_data = pytest.mark.skipif(not processed_data_available(), reason="processed data not found (run preprocessing)")
