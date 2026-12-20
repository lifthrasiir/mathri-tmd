#!/bin/sh
# Build build/cnwalk and build/cnsweep with nvcc (Colab). ARCH: sm_75 for T4, sm_89 for L4, sm_80 for A100.
set -e
cd "$(dirname "$0")"
mkdir -p build
nvcc -O3 -std=c++17 -arch="${ARCH:-sm_75}" -o build/cnwalk src/walk.cu
nvcc -O3 -std=c++17 -arch="${ARCH:-sm_75}" -o build/cnsweep src/sweep.cu
