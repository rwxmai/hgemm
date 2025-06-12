#!/bin/sh
set -eu
cd "$(dirname "$0")"
nvcc -O3 -std=c++17 -arch=native benchmark.cu baseline.cu async_wait.cu double_buffer.cu -lcublas -o gemm
exec ./gemm "$@"
