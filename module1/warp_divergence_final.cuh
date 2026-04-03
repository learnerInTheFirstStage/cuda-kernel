#pragma once
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

// ── compile-time constants ────────────────────────────────────────────────────
inline constexpr int   WARP_SIZE    = 32;
inline constexpr int   THREADS      = 256;
inline constexpr int   ITERS        = 2000;   // enough to be compute-bound
inline constexpr float PEAK_BW_GBS  = 504.0f; // RTX 4070 Ti

// ── CUDA error checking — wrap every CUDA call in production code ─────────────
#define CUDA_CHECK(call)                                                   \
    do {                                                                   \
        cudaError_t err = (call);                                          \
        if (err != cudaSuccess) {                                          \
            fprintf(stderr, "CUDA error at %s:%d — %s\n",                 \
                    __FILE__, __LINE__, cudaGetErrorString(err));           \
            exit(EXIT_FAILURE);                                            \
        }                                                                  \
    } while (0)

// ── benchmark result ──────────────────────────────────────────────────────────
struct BenchResult {
    std::string name;
    float       avg_ms;
    float       slowdown;
};

// ── generic benchmark runner ──────────────────────────────────────────────────
// Takes any kernel with signature (const float*, float*, int)
template <typename KernelFn>
float benchmark(KernelFn kernel,
                const float* d_in, float* d_out,
                int N, int blocks, int threads,
                int runs = 20) {
    // warmup — first launch always has driver overhead
    kernel<<<blocks, threads>>>(d_in, d_out, N);
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < runs; i++) {
        kernel<<<blocks, threads>>>(d_in, d_out, N);
    }
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    return ms / runs;
}

// ── print results table ───────────────────────────────────────────────────────
inline void print_results(const std::vector<BenchResult>& results) {
    printf("\n%-38s %10s %12s\n", "kernel", "time(ms)", "slowdown");
    printf("%-38s %10s %12s\n",
           std::string(38, '-').c_str(),
           std::string(10, '-').c_str(),
           std::string(12, '-').c_str());
    for (const auto& r : results) {
        printf("%-38s %10.3f %11.2fx\n",
               r.name.c_str(), r.avg_ms, r.slowdown);
    }
}