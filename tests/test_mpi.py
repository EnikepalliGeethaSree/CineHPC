"""MPI tests: launch the real training script with mpiexec / mpirun.

The distributed algorithm must give the same parameters whatever the number
of ranks: every row is solved independently and the blocks are assembled with
MPI_Allgatherv, so 1 rank and N ranks have to agree.
"""

import os
import subprocess
import sys

import numpy as np
import pytest

from conftest import PROJECT_ROOT, mpi_launcher, requires_data

LAUNCHER = mpi_launcher()
pytestmark = [requires_data, pytest.mark.skipif(LAUNCHER is None, reason="no mpiexec/mpirun on PATH")]

FILES = ["user_embeddings", "item_embeddings", "user_bias", "item_bias",
         "implicit_user_embeddings", "implicit_item_embeddings"]


def run_training(n_ranks, out_dir, threads=1, backend="numba"):
    cmd = [LAUNCHER, "-n", str(n_ranks)]
    if os.path.basename(LAUNCHER).startswith("mpirun"):
        cmd += ["--oversubscribe"]
    cmd += [sys.executable, os.path.join(PROJECT_ROOT, "hpc_training", "train.py"),
            "--epochs", "2", "--implicit-epochs", "2", "--factors", "8", "--implicit-factors", "8",
            "--threads", str(threads), "--backend", backend, "--no-eval", "--output-dir", str(out_dir)]
    env = dict(os.environ, OMPI_ALLOW_RUN_AS_ROOT="1", OMPI_ALLOW_RUN_AS_ROOT_CONFIRM="1")
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=600, cwd=PROJECT_ROOT, env=env)
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-3000:]
    return {f: np.load(os.path.join(out_dir, "embeddings", f + ".npy")) for f in FILES}, result.stdout


def test_one_rank_and_two_ranks_give_the_same_model(tmp_path):
    one, _ = run_training(1, tmp_path / "np1")
    two, log = run_training(2, tmp_path / "np2")
    assert "MPI ranks: 2" in log
    for name in FILES:
        np.testing.assert_allclose(one[name], two[name], rtol=0, atol=1e-6, err_msg=name)


def test_threaded_and_serial_backends_agree(tmp_path):
    serial, _ = run_training(1, tmp_path / "numpy", backend="numpy")
    threaded, _ = run_training(2, tmp_path / "numba", threads=2, backend="numba")
    for name in FILES:
        np.testing.assert_allclose(serial[name], threaded[name], rtol=0, atol=1e-6, err_msg=name)


def test_run_info_records_the_parallel_configuration(tmp_path):
    import json
    run_training(2, tmp_path / "info", threads=2)
    with open(tmp_path / "info" / "run_info.json") as f:
        info = json.load(f)
    assert info["mpi"]["size"] == 2
    assert info["threads_per_rank"] == 2
    assert len(info["per_rank"]["explicit"]) == 2
    assert sum(r["user_rows"] for r in info["per_rank"]["explicit"]) == info["dataset"]["n_users"]
    assert info["timings_s"]["training_total"] > 0
