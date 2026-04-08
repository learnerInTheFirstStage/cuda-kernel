// gemm_naive.cu
// Module 3: GEMM — K1 Naive Baseline
// Author: Allen Guo
//
// Computes C = alpha*A*B + beta*C for square matrices of size N×N.
// Each thread computes one output element C[row][col] by iterating
// over the full K dimension in a single loop — no tiling, no caching.
//
// Purpose: establish correctness baseline and measure how badly a
// memory-bound GEMM performs vs the roofline compute ceiling.
//
// Build:
//   nvcc -O3 -arch=sm_89 -o gemm_naive gemm_naive.cu -lcublas
// Run:
//   ./gemm_naive
// Expected output:
//   cuBLAS result for correctness reference, then bandwidth/TFLOPS table.

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <chrono>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include "../common/cuda_helpers.cuh"

// ---------------------------------------------------------------------------
// cuBLAS error-checking macro
// ---------------------------------------------------------------------------
#define CUBLAS_CHECK(call)                                                      \
    do {                                                                        \
        cublasStatus_t _s = (call);                                             \
        if (_s != CUBLAS_STATUS_SUCCESS) {                                      \
            fprintf(stderr, "cuBLAS error %s:%d  status=%d\n",                 \
                    __FILE__, __LINE__, (int)_s);                               \
            std::exit(EXIT_FAILURE);                                            \
        }                                                                       \
    } while (0)

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------
constexpr int BLOCK_SIZE = 32;   // 32×32 = 1024 threads per block (SM limit)

// ---------------------------------------------------------------------------
// K1: Naive GEMM kernel
//
// Grid:  (N/BLOCK_SIZE, N/BLOCK_SIZE)  — one block per output tile
// Block: (BLOCK_SIZE, BLOCK_SIZE)      — one thread per output element
//
// Thread (tx, ty) in block (bx, by) computes:
//   C[by*BS + ty][bx*BS + tx] = sum_k A[row][k] * B[k][col]
//
// Memory access pattern:
//   A: row-major read along k → coalesced within a warp (tx varies, k fixed)
//      BUT: each warp reads a different row → 32 separate cache lines per step
//   B: column read along k   → stride-N access → NOT coalesced
//      32 threads read B[k][col], B[k+1][col], ... → one element per cache line
// ---------------------------------------------------------------------------
__global__ void gemm_naive(const float* __restrict__ A,
                            const float* __restrict__ B,
                            float*       __restrict__ C,
                            int N)
{
    const int col = blockIdx.x * BLOCK_SIZE + threadIdx.x;
    const int row = blockIdx.y * BLOCK_SIZE + threadIdx.y;

    if (row >= N || col >= N) return;

    float acc = 0.0f;
    for (int k = 0; k < N; ++k) {
        // A[row][k]: as threadIdx.x varies (warp), row is fixed, k is fixed
        //   → all threads in a warp read the SAME A element (broadcast, ok)
        // B[k][col]: as threadIdx.x varies, col varies
        //   → threads read B[k][col], B[k][col+1], ... → coalesced ✓
        // BUT A[row][k]: as threadIdx.y varies (different warps), row varies
        //   → each warp reads a different row of A → no reuse across warps
        acc += A[row * N + k] * B[k * N + col];
    }
    C[row * N + col] = acc;
}

// ---------------------------------------------------------------------------
// Benchmark helper (reusable template, same pattern as module2)
// Returns TFLOP/s achieved.
// ---------------------------------------------------------------------------
template<typename KernelFn>
static double benchmark_gemm(KernelFn kernel, int N,
                              const char* label,
                              int warmup = 3, int reps = 10)
{
    for (int i = 0; i < warmup; ++i) kernel();
    CUDA_CHECK(cudaDeviceSynchronize());

    auto t0 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < reps; ++i) kernel();
    CUDA_CHECK(cudaDeviceSynchronize());
    auto t1 = std::chrono::high_resolution_clock::now();

    double ms      = std::chrono::duration<double, std::milli>(t1 - t0).count()
                     / reps;
    // 2N³ FLOP for N×N matrix multiply (N² outputs × N multiply-adds × 2)
    double tflops  = 2.0 * N * N * N / (ms * 1e-3) / 1e12;
    double pct_peak = tflops / 39.9 * 100.0;  // 4070 Ti FP32 peak ~39.9 TFLOP/s

    printf("  %-28s  %8.3f ms   %6.3f TFLOP/s  (%5.1f%% of peak)\n",
           label, ms, tflops, pct_peak);
    return tflops;
}

// ---------------------------------------------------------------------------
// Correctness: compare two matrices element-wise with tolerance
// ---------------------------------------------------------------------------
static bool verify(const float* ref, const float* out, int N, const char* label)
{
    // For large N, floating-point accumulation order differs between
    // our kernel and cuBLAS. Use a relative tolerance.
    constexpr float REL_TOL = 1e-3f;
    int mismatches = 0;
    for (int i = 0; i < N * N; ++i) {
        float diff = std::abs(ref[i] - out[i]);
        float mag  = std::max(std::abs(ref[i]), 1e-5f);
        if (diff / mag > REL_TOL) {
            if (++mismatches <= 5)
                fprintf(stderr, "  MISMATCH [%s] i=%d ref=%.4f got=%.4f\n",
                        label, i, ref[i], out[i]);
        }
    }
    if (mismatches == 0) {
        printf("  PASS [%s]\n", label);
        return true;
    }
    printf("  FAIL [%s]  %d mismatches\n", label, mismatches);
    return false;
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------
int main()
{
    print_device_info();

    // N=4096: large enough to saturate the GPU, same size as module2
    // for apples-to-apples roofline comparison.
    // Arithmetic intensity at N=4096: N/6 ≈ 683 FLOP/byte (compute-bound)
    constexpr int N = 4096;

    printf("Matrix size : %d × %d  (%.0f MB per matrix)\n",
           N, N, 1.0 * N * N * sizeof(float) / 1e6);
    printf("Arithmetic intensity (theory): %.0f FLOP/byte\n",
           static_cast<double>(N) / 6.0);
    printf("Roofline knee: %.0f FLOP/byte  → GEMM is compute-bound\n\n",
           39.9e12 / (340e9));

    // ---- Host allocation ---------------------------------------------------
    std::vector<float> h_A(N * N), h_B(N * N), h_C(N * N);
    std::vector<float> h_ref(N * N);

    // Random initialisation — small values to avoid fp32 overflow
    for (int i = 0; i < N * N; ++i) {
        h_A[i] = (float)(rand() % 10) / 10.0f - 0.5f;
        h_B[i] = (float)(rand() % 10) / 10.0f - 0.5f;
    }

    // ---- Device allocation -------------------------------------------------
    float *d_A{}, *d_B{}, *d_C{}, *d_ref{};
    CUDA_CHECK(cudaMalloc(&d_A,   N * N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_B,   N * N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_C,   N * N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ref, N * N * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), N * N * sizeof(float),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), N * N * sizeof(float),
                          cudaMemcpyHostToDevice));

    // ---- cuBLAS reference --------------------------------------------------
    // cuBLAS uses column-major convention. To compute C = A*B in row-major,
    // we exploit the identity:
    //   C = A*B  ↔  Cᵀ = Bᵀ*Aᵀ
    // Since cuBLAS sees our row-major A as column-major Aᵀ, calling
    // cublasSgemm(B, A) effectively computes Bᵀ*Aᵀ = (A*B)ᵀ = Cᵀ,
    // which is C in row-major. No transposition needed.
    cublasHandle_t handle;
    CUBLAS_CHECK(cublasCreate(&handle));

    const float alpha = 1.0f, beta = 0.0f;
    CUBLAS_CHECK(cublasSgemm(handle,
                             CUBLAS_OP_N, CUBLAS_OP_N,
                             N, N, N,
                             &alpha,
                             d_B, N,   // "A" in column-major = our B
                             d_A, N,   // "B" in column-major = our A
                             &beta,
                             d_ref, N));
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_ref.data(), d_ref, N * N * sizeof(float),
                          cudaMemcpyDeviceToHost));

    // ---- Grid / block config -----------------------------------------------
    dim3 block(BLOCK_SIZE, BLOCK_SIZE);
    dim3 grid((N + BLOCK_SIZE - 1) / BLOCK_SIZE,
              (N + BLOCK_SIZE - 1) / BLOCK_SIZE);
    printf("Grid: (%d, %d)  Block: (%d, %d)\n\n",
           grid.x, grid.y, block.x, block.y);

    // ---- Correctness check -------------------------------------------------
    printf("Correctness:\n");
    auto run_naive = [&]{
        gemm_naive<<<grid, block>>>(d_A, d_B, d_C, N);
    };
    run_naive();
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_C.data(), d_C, N * N * sizeof(float),
                          cudaMemcpyDeviceToHost));
    verify(h_ref.data(), h_C.data(), N, "naive vs cuBLAS");

    // ---- Benchmark ---------------------------------------------------------
    printf("\nPerformance (N=%d):\n", N);
    printf("  %-28s  %10s   %14s\n", "Kernel", "Time", "Throughput");
    printf("  %-28s  %10s   %14s\n",
           "----------------------------", "----------", "--------------");

    double tflops_naive = benchmark_gemm(run_naive, N, "K1 naive");

    // cuBLAS benchmark — same harness for fair comparison
    auto run_cublas = [&]{
        cublasSgemm(handle,
                    CUBLAS_OP_N, CUBLAS_OP_N,
                    N, N, N,
                    &alpha, d_B, N, d_A, N,
                    &beta,  d_ref, N);
    };
    double tflops_cublas = benchmark_gemm(run_cublas, N, "cuBLAS SGEMM");

    printf("\nK1 naive is %.1f× slower than cuBLAS\n",
           tflops_cublas / tflops_naive);

    // ---- Roofline analysis printout ----------------------------------------
    printf("\nRoofline analysis:\n");
    printf("  Peak compute          : 39.9 TFLOP/s\n");
    printf("  Peak bandwidth        : ~340 GB/s (measured)\n");
    printf("  Roofline knee         : %.0f FLOP/byte\n", 39.9e12 / 340e9);
    printf("  GEMM arith. intensity : %.0f FLOP/byte  (compute-bound)\n",
           static_cast<double>(N) / 6.0);
    printf("  K1 effective AI       : ~0.25 FLOP/byte (memory-bound!)\n");
    printf("  → K1 wastes ~%.0f%% of potential compute\n",
           (1.0 - tflops_naive / 39.9) * 100.0);

    CUBLAS_CHECK(cublasDestroy(handle));
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));
    CUDA_CHECK(cudaFree(d_ref));
    return 0;
}
