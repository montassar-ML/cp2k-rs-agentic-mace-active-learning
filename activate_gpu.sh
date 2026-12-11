#!/bin/bash

source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/activate_project.sh"

export NVIDIA_SDK="${NVIDIA_SDK:-/opt/nvidia/hpc_sdk/Linux_x86_64/25.5}"
export CUDA_ROOT="$NVIDIA_SDK/cuda/12.9"
export CUDA_MATH_ROOT="$NVIDIA_SDK/math_libs/12.9"

export PATH="$CUDA_ROOT/bin:$PATH"

export LD_LIBRARY_PATH="$MPI_ROOT/lib:$CUDA_ROOT/targets/x86_64-linux/lib:$CUDA_MATH_ROOT/targets/x86_64-linux/lib:$NVIDIA_SDK/compilers/lib"

export CP2K_RS_VARIANT=cuda12
export CP2K_RS_REQUIRE_GPU=1

export CUDA_VISIBLE_DEVICES="${1:-0}"

echo "========================================"
echo "CP2K-rs GPU environment activated"
echo "Backend: $CP2K_RS_VARIANT"
echo "Visible GPUs: $CUDA_VISIBLE_DEVICES"
echo "========================================"
