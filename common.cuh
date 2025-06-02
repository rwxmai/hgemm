#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_pipeline.h>
#include <mma.h>

namespace w = nvcuda::wmma;
constexpr int M = 64, N = 128, K = 64, threads = 256;

struct Tile {
    alignas(32) half a[M][K], b[K][N];
};

template<bool async_copy, int rows, int cols>
__device__ void copy_tile(half (&dst)[rows][cols], const half* src, int stride) {
    // 8 halves fit in one 16 byte copy and n is always a multiple of 128
    for (int i = threadIdx.x * 8; i < rows * cols; i += threads * 8) {
        half* d = &dst[i / cols][i % cols];
        const half* s = src + (i / cols) * stride + i % cols;
        if constexpr (!async_copy)
            *reinterpret_cast<int4*>(d) = *reinterpret_cast<const int4*>(s);
        else
            __pipeline_memcpy_async(d, s, 16);
    }
}

template<bool async_copy>
__device__ void load(Tile& t, const half* a, const half* b, int n, int k) {
    copy_tile<async_copy>(t.a, a + k, n);
    copy_tile<async_copy>(t.b, b + k * n, n);
    if constexpr (async_copy) __pipeline_commit();
}

using Acc = w::fragment<w::accumulator, 16, 16, 16, float>[2][2];

__device__ inline void multiply(Acc& acc, const Tile& t) {
    const int warp = threadIdx.x / 32;
    const int y = warp / 4 * 32, x = warp % 4 * 32;
    #pragma unroll
    for (int p = 0; p < K; p += 16) {
        w::fragment<w::matrix_a, 16, 16, 16, half, w::row_major> fa[2];
        w::fragment<w::matrix_b, 16, 16, 16, half, w::row_major> fb[2];
        for (int i = 0; i < 2; ++i) {
            w::load_matrix_sync(fa[i], &t.a[y + i * 16][p], K);
            w::load_matrix_sync(fb[i], &t.b[p][x + i * 16], N);
        }
        for (int i = 0; i < 2; ++i)
            for (int j = 0; j < 2; ++j)
                w::mma_sync(acc[i][j], fa[i], fb[j], acc[i][j]);
    }
}

__device__ inline void store(const Acc& acc, float* c, int n) {
    const int warp = threadIdx.x / 32;
    const int y = warp / 4 * 32, x = warp % 4 * 32;
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j)
            w::store_matrix_sync(c + (y + i * 16) * n + x + j * 16,
                                 acc[i][j], n, w::mem_row_major);
}

__global__ void baseline(const half* a, const half* b, float* c, int n);
__global__ void async_wait(const half* a, const half* b, float* c, int n);
__global__ void double_buffer(const half* a, const half* b, float* c, int n);
