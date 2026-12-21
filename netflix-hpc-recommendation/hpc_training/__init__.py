"""HPC training package: distributed ALS (MPI) with threaded kernels (numba/OpenMP-style).

Note: importing the package does not import mpi4py, so the web app can use
hpc_training.hybrid_model without MPI installed.
"""
