#!/bin/bash

export PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

source "$PROJECT_ROOT/.venv/bin/activate"

export MPI_ROOT="${MPI_ROOT:-/opt/nvidia/hpc_sdk/Linux_x86_64/25.5/comm_libs/12.9/openmpi4/openmpi-4.1.5}"

export PATH="$MPI_ROOT/bin:$VIRTUAL_ENV/bin:/usr/bin:/bin"
export LD_LIBRARY_PATH="$MPI_ROOT/lib"
export OPAL_PREFIX="$MPI_ROOT"

export OMP_NUM_THREADS=1
export CP2K_RS_CACHE_DIR="$PROJECT_ROOT/.worker_cache"
export CP2K_RS_VARIANT=cpu

unset CP2K_RS_WORKER
unset CP2K_WORKER_BIN

echo "CP2K-rs HER project environment activated."
echo "Python: $(which python)"
echo "MPI: $(which mpirun)"
echo "Backend: $CP2K_RS_VARIANT"
