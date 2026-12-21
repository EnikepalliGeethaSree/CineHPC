#!/usr/bin/env bash
# OPTIONAL: install the NVIDIA CUDA toolkit on Ubuntu 22.04 to compile
# hpc_training/cuda_kernels.cu. The training pipeline does NOT need CUDA:
# it runs on CPUs with MPI + threads. Requires an NVIDIA GPU and driver.
set -euo pipefail
if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "No NVIDIA driver found (nvidia-smi missing). Install the GPU driver first, or skip CUDA." >&2
    exit 1
fi
. /etc/os-release
if [ "$ID" != "ubuntu" ] || [ "$VERSION_ID" != "22.04" ]; then
    echo "This script targets Ubuntu 22.04; see https://developer.nvidia.com/cuda-downloads for $PRETTY_NAME" >&2
    exit 1
fi
wget -q https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb
rm cuda-keyring_1.1-1_all.deb
sudo apt-get update
sudo apt-get install -y cuda-toolkit-12-4
export PATH=/usr/local/cuda/bin:$PATH
nvcc --version
echo "Compile the kernels with:"
echo "  nvcc -O3 -o hpc_training/als_cuda hpc_training/cuda_kernels.cu && ./hpc_training/als_cuda"
