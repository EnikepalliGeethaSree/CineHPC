#!/usr/bin/env bash
# Install an MPI implementation + mpi4py.
#   Ubuntu/Debian: Open MPI from apt     macOS: Open MPI from Homebrew
#   Windows: install Microsoft MPI (msmpisetup.exe) manually, then: pip install mpi4py
set -euo pipefail
if [ -f /etc/debian_version ]; then
    sudo apt-get update
    sudo apt-get install -y openmpi-bin libopenmpi-dev build-essential
elif [ -f /etc/redhat-release ]; then
    sudo dnf install -y openmpi openmpi-devel gcc gcc-c++
    echo 'Add Open MPI to PATH:  export PATH=/usr/lib64/openmpi/bin:$PATH'
    export PATH=/usr/lib64/openmpi/bin:$PATH
elif [ "$(uname)" = "Darwin" ]; then
    brew install open-mpi
else
    echo "Unsupported OS. On Windows install Microsoft MPI: https://learn.microsoft.com/message-passing-interface/microsoft-mpi" >&2
    exit 1
fi
python3 -m pip install mpi4py==3.1.4
mpirun --version | head -1
python3 -c "from mpi4py import MPI; print('mpi4py OK:', MPI.Get_library_version().splitlines()[0])"
mpirun -np 2 --oversubscribe python3 -c "from mpi4py import MPI; c = MPI.COMM_WORLD; print(f'rank {c.rank}/{c.size}')"
