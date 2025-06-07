#include "common.cuh"

__global__ void double_buffer(const half* a, const half* b, float* c, int n) {
    a += blockIdx.y * M * n;
    b += blockIdx.x * N;
    Acc acc;
    for (auto& r : acc) for (auto& f : r) w::fill_fragment(f, 0.f);

    __shared__ Tile tiles[2];
    load<true>(tiles[0], a, b, n, 0);
    for (int k = 0; k < n; k += K) {
        int slot = (k / K) % 2;
        __pipeline_wait_prior(0);
        __syncthreads();

        // we can fill the other buffer while all 8 warps are still reading this one
        if (k + K < n) load<true>(tiles[1 - slot], a, b, n, k + K);
        multiply(acc, tiles[slot]);
        __syncthreads();
    }
    store(acc, c + blockIdx.y * M * n + blockIdx.x * N, n);
}
