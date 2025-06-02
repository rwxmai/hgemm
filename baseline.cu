#include "common.cuh"

__global__ void baseline(const half* a, const half* b, float* c, int n) {
    a += blockIdx.y * M * n;
    b += blockIdx.x * N;
    Acc acc;
    for (auto& r : acc) for (auto& f : r) w::fill_fragment(f, 0.f);

    __shared__ Tile tile;
    for (int k = 0; k < n; k += K) {
        load<false>(tile, a, b, n, k);
        __syncthreads();
        multiply(acc, tile);
        __syncthreads();
    }
    store(acc, c + blockIdx.y * M * n + blockIdx.x * N, n);
}
