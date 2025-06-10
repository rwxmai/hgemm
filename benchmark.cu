#include "common.cuh"
#include <cublas_v2.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#define CHECK(call) do { int err = (call); if (err) { \
    std::fprintf(stderr, "%s failed (%d) at line %d\n", #call, err, __LINE__); \
    std::exit(1); } } while (0)

int main(int argc, char** argv) {
    char* end = nullptr;
    long size = argc > 1 ? std::strtol(argv[1], &end, 10) : 2048;
    if (argc > 2 || (end && *end) || size < 128 || size > 16384 || size % 128) {
        std::fprintf(stderr, "usage: ./bench.sh [multiple of 128, up to 16384]\n");
        return 2;
    }
    int n = int(size), count = n * n;
    cudaDeviceProp gpu{};
    CHECK(cudaGetDeviceProperties(&gpu, 0));
    std::printf("%s  n=%d\n", gpu.name, n);
    if (gpu.major < 8) { std::fprintf(stderr, "Requires SM 80 or newer\n"); return 1; }

    half *a, *b;
    float* c;
    CHECK(cudaMalloc(&a, count * sizeof(half)));
    CHECK(cudaMalloc(&b, count * sizeof(half)));
    CHECK(cudaMalloc(&c, count * sizeof(float)));
    // even at n = 16384 the largest possible sum is 65536 so we can check every float exactly
    std::mt19937 rng(42);
    std::vector<half> input(count);
    for (half* dst : {a, b}) {
        for (auto& v : input) v = __float2half(float(int(rng() % 5) - 2));
        CHECK(cudaMemcpy(dst, input.data(), count * sizeof(half), cudaMemcpyHostToDevice));
    }

    cublasHandle_t handle;
    CHECK(cublasCreate(&handle));
    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));
    std::vector<float> ref(count), out(count);
    float cublas_ms = 0;
    auto bench = [&](const char* name, auto run, bool reference = false) {
        // leave NaNs wherever a kernel misses a store
        CHECK(cudaMemset(c, 0xff, count * sizeof(float)));
        run();
        CHECK(cudaGetLastError());
        CHECK(cudaMemcpy(out.data(), c, count * sizeof(float), cudaMemcpyDeviceToHost));
        if (reference) ref = out;
        else for (int i = 0; i < count; ++i) {
            if (out[i] != ref[i]) {
                std::fprintf(stderr, "%s [%d,%d] got %g expected %g\n",
                             name, i / n, i % n, out[i], ref[i]);
                std::exit(1);
            }
        }
        constexpr int batches = 7, reps = 10;
        float times[batches];
        for (float& ms : times) {
            CHECK(cudaEventRecord(start));
            for (int i = 0; i < reps; ++i) run();
            CHECK(cudaGetLastError());
            CHECK(cudaEventRecord(stop));
            CHECK(cudaEventSynchronize(stop));
            CHECK(cudaEventElapsedTime(&ms, start, stop));
            ms /= reps;
        }
        std::sort(times, times + batches);
        float ms = times[batches / 2];
        if (reference) cublas_ms = ms;
        std::printf("%-16s %9.4f ms  %7.2f TFLOP/s  %6.1f%% of cuBLAS\n",
                    name, ms, 2.0 * n * n * n / (ms * 1e9), 100 * cublas_ms / ms);
    };

    // cuBLAS reads both matrices transposed so pass B first to get (AB)^T
    float one = 1, zero = 0;
    bench("cuBLAS", [&] {
        CHECK(cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &one,
            b, CUDA_R_16F, n, a, CUDA_R_16F, n, &zero, c, CUDA_R_32F, n,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    }, true);
    dim3 grid(n / N, n / M);
    bench("WMMA",          [&] { baseline<<<grid, threads>>>(a, b, c, n); });
    bench("async + wait",  [&] { async_wait<<<grid, threads>>>(a, b, c, n); });
    bench("double buffer", [&] { double_buffer<<<grid, threads>>>(a, b, c, n); });
    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));
    CHECK(cublasDestroy(handle));
    CHECK(cudaFree(a));
    CHECK(cudaFree(b));
    CHECK(cudaFree(c));
}
