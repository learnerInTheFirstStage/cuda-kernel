// gemm_smem.cu
// Module 3: GEMM — K2 Shared Memory Tiling
// Author: Allen Guo
//
// Builds on K1 (gemm_naive.cu) by staging a TILE_SIZE×TILE_SIZE sub-block
// of A and B into shared memory before computing. Each element of A and B
// is loaded from global memory exactly once per block, then reused TILE_SIZE
// times from fast shared memory — reducing global memory traffic by TILE_SIZE×.
//
// Arithmetic intensity:
//   K1: ~0.25 FLOP/byte  (every multiply reads from global mem)
//   K2: ~0.25 × TILE_SIZE = ~8 FLOP/byte  (still memory-bound, but much less so)
//
// Build:
//   nvcc -O3 -arch=sm_89 -o gemm_smem gemm_smem.cu -lcublas
// Run:
//   ./gemm_smem

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <chrono>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include "../common/cuda_helpers.cuh"

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------
constexpr int TILE_SIZE = 32;   // tile side — matches warp size for coalescing

// ---------------------------------------------------------------------------
// K1: Naive kernel — kept here for direct comparison in the same binary
// ---------------------------------------------------------------------------
__global__ void gemm_naive(const float* __restrict__ A,
                            const float* __restrict__ B,
                            float*       __restrict__ C,
                            int N)
{
    const int col = blockIdx.x * TILE_SIZE + threadIdx.x;
    const int row = blockIdx.y * TILE_SIZE + threadIdx.y;
    if (row >= N || col >= N) return;

    float acc = 0.0f;
    for (int k = 0; k < N; ++k)
        acc += A[row * N + k] * B[k * N + col];
    C[row * N + col] = acc;
}

// ---------------------------------------------------------------------------
// K2: Shared memory tiling
//
// Grid:  (N/TILE_SIZE, N/TILE_SIZE)
// Block: (TILE_SIZE, TILE_SIZE)  — 32×32 = 1024 threads
//
// Each block computes one TILE_SIZE×TILE_SIZE sub-matrix of C.
// The K dimension is traversed in TILE_SIZE-wide steps (tiles).
//
// Per tile iteration t:
//   1. Thread (tx,ty) loads A[row][t*T+tx] into As[ty][tx]  — coalesced:
//      consecutive threads (same ty, varying tx) read consecutive columns
//   2. Thread (tx,ty) loads B[t*T+ty][col] into Bs[ty][tx]  — coalesced:
//      consecutive threads (same ty, varying tx) read consecutive columns
//   3. __syncthreads() — all threads must finish loading before any computes
//   4. Inner loop k=0..T-1: acc += As[ty][k] * Bs[k][tx]
//      Both reads are from SMEM — ~10 TB/s vs ~340 GB/s for global mem
//   5. __syncthreads() — all threads must finish computing before next tile
//      overwrites As/Bs
//
// Global memory traffic reduction:
//   K1: each thread reads N elements of A and N elements of B → 2N reads/thread
//   K2: each tile loads T×T elements shared among T² threads
//       → each element read once per tile, reused T times → 2N/T reads/thread
// ---------------------------------------------------------------------------
__global__ void gemm_smem(const float* __restrict__ A,
                           const float* __restrict__ B,
                           float*       __restrict__ C,
                           int N)
{
    // Shared memory tiles — allocated once per block, reused across tile steps
    __shared__ float As[TILE_SIZE][TILE_SIZE];
    __shared__ float Bs[TILE_SIZE][TILE_SIZE];

    const int tx  = threadIdx.x;
    const int ty  = threadIdx.y;
    const int col = blockIdx.x * TILE_SIZE + tx;   // output column in C
    const int row = blockIdx.y * TILE_SIZE + ty;   // output row in C

    float acc = 0.0f;

    // Outer loop: step through the K dimension one tile at a time
    const int num_tiles = (N + TILE_SIZE - 1) / TILE_SIZE;
    for (int t = 0; t < num_tiles; ++t) {

        // ---- Step 1: cooperative load of A tile ----------------------------
        // Thread (tx,ty) loads A[row][t*T+tx]
        // Threads in the same warp (same ty, varying tx) access consecutive
        // columns → coalesced global read.
        // Guard: handle matrices whose size is not a multiple of TILE_SIZE.
        const int a_col = t * TILE_SIZE + tx;
        As[ty][tx] = (row < N && a_col < N) ? A[row * N + a_col] : 0.0f;

        // ---- Step 2: cooperative load of B tile ----------------------------
        // Thread (tx,ty) loads B[t*T+ty][col]
        // Threads in the same warp (same ty, varying tx) access consecutive
        // columns of B → coalesced global read.
        const int b_row = t * TILE_SIZE + ty;
        Bs[ty][tx] = (b_row < N && col < N) ? B[b_row * N + col] : 0.0f;

        // ---- Step 3: synchronise before computing --------------------------
        // Without this barrier, fast threads could start reading As/Bs before
        // slow threads have finished writing them.
        __syncthreads();

        // ---- Step 4: inner product over the tile ---------------------------
        // All operands come from SMEM — no global memory access here.
        // Compiler will typically unroll this loop and keep data in registers.
        #pragma unroll
        for (int k = 0; k < TILE_SIZE; ++k)
            acc += As[ty][k] * Bs[k][tx];

        // ---- Step 5: synchronise before next tile overwrites SMEM ----------
        // Without this, a fast thread starting tile t+1 would overwrite As/Bs
        // while slow threads are still reading them in step 4.
        __syncthreads();
    }

    // Write result — each thread writes exactly one element of C
    if (row < N && col < N)
        C[row * N + col] = acc;
}

// ---------------------------------------------------------------------------
// Benchmark helper — returns TFLOP/s
// ---------------------------------------------------------------------------
template<typename Fn>
static double benchmark_gemm(Fn kernel, int N, const char* label,
                              int warmup = 3, int reps = 10)
{
    for (int i = 0; i < warmup; ++i) kernel();
    CUDA_CHECK(cudaDeviceSynchronize());

    auto t0 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < reps; ++i) kernel();
    CUDA_CHECK(cudaDeviceSynchronize());
    auto t1 = std::chrono::high_resolution_clock::now();

    double ms     = std::chrono::duration<double, std::milli>(t1 - t0).count() / reps;
    double tflops = 2.0 * N * N * N / (ms * 1e-3) / 1e12;
    printf("  %-28s  %8.3f ms   %6.3f TFLOP/s  (%5.1f%% of peak)\n",
           label, ms, tflops, tflops / 39.9 * 100.0);
    return tflops;
}

// ---------------------------------------------------------------------------
// Correctness check
// ---------------------------------------------------------------------------
static bool verify(const float* ref, const float* out, int N, const char* label)
{
    constexpr float REL_TOL = 1e-3f;
    int mismatches = 0;
    for (int i = 0; i < N * N; ++i) {
        float diff = std::abs(ref[i] - out[i]);
        float mag  = std::max(std::abs(ref[i]), 1e-5f);
        if (diff / mag > REL_TOL && ++mismatches <= 5)
            fprintf(stderr, "  MISMATCH [%s] i=%d ref=%.4f got=%.4f\n",
                    label, i, ref[i], out[i]);
    }
    printf("  %s [%s]\n", mismatches == 0 ? "PASS" : "FAIL", label);
    return mismatches == 0;
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------
int main()
{
    print_device_info();

    constexpr int N = 4096;
    printf("Matrix : %d×%d  |  Tile : %d×%d  |  Tiles per dim : %d\n\n",
           N, N, TILE_SIZE, TILE_SIZE, N / TILE_SIZE);

    // ---- Host data ---------------------------------------------------------
    std::vector<float> h_A(N * N), h_B(N * N), h_C(N * N), h_ref(N * N);
    for (int i = 0; i < N * N; ++i) {
        h_A[i] = (float)(rand() % 10) / 10.0f - 0.5f;
        h_B[i] = (float)(rand() % 10) / 10.0f - 0.5f;
    }

    // ---- Device data -------------------------------------------------------
    float *d_A{}, *d_B{}, *d_C{}, *d_ref{};
    CUDA_CHECK(cudaMalloc(&d_A,   N * N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_B,   N * N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_C,   N * N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ref, N * N * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), N * N * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), N * N * sizeof(float), cudaMemcpyHostToDevice));

    // ---- cuBLAS reference --------------------------------------------------
    cublasHandle_t handle;
    CUBLAS_CHECK(cublasCreate(&handle));
    const float alpha = 1.0f, beta = 0.0f;
    // Row-major A*B = column-major B*A (swap args, both OP_N)
    CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                             N, N, N, &alpha,
                             d_B, N, d_A, N, &beta, d_ref, N));
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_ref.data(), d_ref, N * N * sizeof(float),
                          cudaMemcpyDeviceToHost));

    // ---- Grid / block ------------------------------------------------------
    dim3 block(TILE_SIZE, TILE_SIZE);
    dim3 grid(N / TILE_SIZE, N / TILE_SIZE);

    // ---- Correctness -------------------------------------------------------
    printf("Correctness:\n");

    auto run_naive = [&]{ gemm_naive<<<grid, block>>>(d_A, d_B, d_C, N); };
    run_naive();
    CUDA_CHECK(cudaMemcpy(h_C.data(), d_C, N * N * sizeof(float), cudaMemcpyDeviceToHost));
    verify(h_ref.data(), h_C.data(), N, "K1 naive");

    auto run_smem = [&]{ gemm_smem<<<grid, block>>>(d_A, d_B, d_C, N); };
    run_smem();
    CUDA_CHECK(cudaMemcpy(h_C.data(), d_C, N * N * sizeof(float), cudaMemcpyDeviceToHost));
    verify(h_ref.data(), h_C.data(), N, "K2 smem");

    // ---- Benchmark ---------------------------------------------------------
    printf("\nPerformance (N=%d):\n", N);
    printf("  %-28s  %8s   %14s\n", "Kernel", "Time", "Throughput");
    printf("  %-28s  %8s   %14s\n",
           "----------------------------", "--------", "--------------");

    double tf_naive  = benchmark_gemm(run_naive,  N, "K1 naive");
    double tf_smem   = benchmark_gemm(run_smem,   N, "K2 smem tiling");

    auto run_cublas = [&]{
        cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                    N, N, N, &alpha, d_B, N, d_A, N, &beta, d_ref, N);
    };
    double tf_cublas = benchmark_gemm(run_cublas, N, "cuBLAS SGEMM");

    printf("\nSpeedup K2 vs K1   : %.1f×\n",  tf_smem   / tf_naive);
    printf("cuBLAS vs K2       : %.1f×\n",    tf_cublas / tf_smem);
    printf("K2 arith. intensity: ~%.1f FLOP/byte  (theory: N/6 / TILE_SIZE × TILE_SIZE = %.1f)\n",
           (double)N / 6.0,          // effective AI with perfect tiling
           (double)N / 6.0);

    CUBLAS_CHECK(cublasDestroy(handle));
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));
    CUDA_CHECK(cudaFree(d_ref));
    return 0;
}
