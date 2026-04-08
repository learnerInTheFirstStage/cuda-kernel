// gemm_register.cu
// Module 3: GEMM — K3 Register Tiling
// Author: Allen Guo
//
// Each thread computes a BM×BN (8×8) sub-block of C instead of a single
// element. This achieves two things:
//
//   1. Higher arithmetic intensity vs SMEM:
//      K2 inner loop: 2 SMEM reads → 1 FMA  (AI = 0.5 FLOP/read)
//      K3 inner loop: load 8 A-regs + 8 B-regs → 64 FMAs (AI = 4 FLOP/read)
//      8× fewer SMEM accesses per unit of compute.
//
//   2. Instruction-level parallelism (ILP):
//      K2: one accumulator → serial dependency chain, ILP = 1
//      K3: 64 independent accumulators → compiler can issue 64 independent
//          FMAs, filling the FMA pipeline even when individual ops are
//          waiting on prior results (FMA latency ~4 cycles on Ada).
//
// Block / grid dimensions:
//   BM = BN = 128   block output tile (rows and cols of C per block)
//   BK = 16         tile depth (K-dimension strip per outer loop iteration)
//   TM = TN = 8     per-thread output sub-tile
//   Threads per block: (BM/TM) × (BN/TN) = 16 × 16 = 256
//
// Shared memory per block:
//   As[BK][BM] = 16×128 × 4 bytes = 8 KB
//   Bs[BK][BN] = 16×128 × 4 bytes = 8 KB
//   Total = 16 KB  (well within 100 KB/SM on RTX 4070 Ti)
//   Allows ~6 concurrent blocks per SM vs ~1 for K2.
//
// Build:
//   nvcc -O3 -arch=sm_89 -o gemm_register gemm_register.cu -lcublas
// Run:
//   ./gemm_register

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <chrono>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include "../common/cuda_helpers.cuh"

// ---------------------------------------------------------------------------
// Tile dimensions — tuned for 4070 Ti (Ada, sm_89)
// Changing these values changes occupancy and register pressure:
//   BM/BN larger → more reuse, more registers, lower occupancy
//   BK larger    → more reuse, larger SMEM footprint
//   TM/TN larger → more ILP, more registers per thread
// ---------------------------------------------------------------------------
constexpr int BM = 128;   // block tile rows
constexpr int BN = 128;   // block tile cols
constexpr int BK = 16;    // block tile depth
constexpr int TM = 8;     // thread tile rows
constexpr int TN = 8;     // thread tile cols

// Derived: threads per block
constexpr int THREADS = (BM / TM) * (BN / TN);   // 16 × 16 = 256

// ---------------------------------------------------------------------------
// K2: Shared memory tiling (kept for comparison)
// ---------------------------------------------------------------------------
constexpr int TILE_K2 = 32;
__global__ void gemm_smem(const float* __restrict__ A,
                           const float* __restrict__ B,
                           float*       __restrict__ C,
                           int N)
{
    __shared__ float As[TILE_K2][TILE_K2];
    __shared__ float Bs[TILE_K2][TILE_K2];
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int col = blockIdx.x * TILE_K2 + tx;
    const int row = blockIdx.y * TILE_K2 + ty;
    float acc = 0.0f;
    for (int t = 0; t < (N + TILE_K2 - 1) / TILE_K2; ++t) {
        const int a_col = t * TILE_K2 + tx;
        const int b_row = t * TILE_K2 + ty;
        As[ty][tx] = (row < N && a_col < N) ? A[row * N + a_col] : 0.0f;
        Bs[ty][tx] = (b_row < N && col  < N) ? B[b_row * N + col] : 0.0f;
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < TILE_K2; ++k) acc += As[ty][k] * Bs[k][tx];
        __syncthreads();
    }
    if (row < N && col < N) C[row * N + col] = acc;
}

// ---------------------------------------------------------------------------
// K3: Register tiling kernel
//
// Thread layout within a block:
//   threadIdx.x — thread column within the 16×16 thread grid (0..15)
//   threadIdx.y — thread row    within the 16×16 thread grid (0..15)
//   (using 1D threadIdx.x with manual row/col decomposition for clarity)
//
// Each thread is responsible for a TM×TN (8×8) sub-tile of C located at:
//   rows: blockRow + thread_row * TM  ..  blockRow + thread_row * TM + TM - 1
//   cols: blockCol + thread_col * TN  ..  blockCol + thread_col * TN + TN - 1
//
// SMEM layout:
//   As[BK][BM]:  A tile stored with K as the fast (row) index so that
//                the inner loop reads As[k][thread_row*TM .. +TM-1]
//                in a stride-1 pattern from SMEM.
//   Bs[BK][BN]:  B tile, same reasoning for the col dimension.
//
// Load pattern (256 threads loading BK×BM = 2048 floats into As):
//   Each thread loads (BK*BM)/THREADS = 8 elements of As.
//   We assign a flat linear index and decompose into (k, m) coordinates
//   so that threads in the same warp access consecutive memory addresses
//   → coalesced global reads.
// ---------------------------------------------------------------------------
__global__ void gemm_register(const float* __restrict__ A,
                               const float* __restrict__ B,
                               float*       __restrict__ C,
                               int N)
{
    // ---- Identify this thread's position ----------------------------------
    // 1D thread block of 256; decompose into 2D (16×16) manually.
    const int tid       = threadIdx.x;                   // 0..255
    const int thread_col = tid % (BN / TN);              // 0..15  (col in thread grid)
    const int thread_row = tid / (BN / TN);              // 0..15  (row in thread grid)

    // Block's top-left corner in C
    const int block_row = blockIdx.y * BM;
    const int block_col = blockIdx.x * BN;

    // ---- Shared memory tiles ----------------------------------------------
    // As: shape [BK][BM] — stores a BK×BM strip of A
    // Bs: shape [BK][BN] — stores a BK×BN strip of B
    __shared__ float As[BK][BM];
    __shared__ float Bs[BK][BN];

    // ---- Per-thread register accumulators ---------------------------------
    // TM×TN = 64 independent floats. The compiler keeps these in registers
    // as long as we don't spill — verify with:
    //   nvcc --ptxas-options=-v gemm_register.cu ...
    // and look for "spills" in the ptxas output.
    float acc[TM][TN] = {};   // zero-initialise

    // ---- Precompute load indices for As and Bs ----------------------------
    // Each thread loads a fixed set of elements every outer iteration.
    // We use a flat linear scheme: thread `tid` loads elements at positions
    //   tid, tid + THREADS, tid + 2*THREADS, ...
    // in the flattened As/Bs arrays. This guarantees coalesced access.

    // For As (BK×BM = 16×128 = 2048 elements, 256 threads → 8 each):
    const int as_row = tid / BM;           // which BK row this thread starts at
    const int as_col = tid % BM;           // which BM col this thread loads
    // For Bs (BK×BN = 16×128 = 2048 elements, 256 threads → 8 each):
    const int bs_row = tid / BN;           // which BK row
    const int bs_col = tid % BN;           // which BN col

    // Number of elements each thread loads per tile (= BK*BM / THREADS = 8)
    constexpr int A_LOADS = (BK * BM) / THREADS;
    constexpr int B_LOADS = (BK * BN) / THREADS;

    // ---- Outer loop: step through K in BK-wide tiles ----------------------
    const int num_tiles = (N + BK - 1) / BK;

    for (int t = 0; t < num_tiles; ++t) {

        // ---- Load A tile into As ------------------------------------------
        // Thread tid loads A_LOADS elements from global mem into As.
        // Access pattern in global A: row = block_row + as_col,
        //                             col = t*BK + as_row + stride*i
        // Consecutive tids differ by 1 in as_col (since as_col = tid % BM)
        // → consecutive global memory addresses → coalesced read.
        #pragma unroll
        for (int i = 0; i < A_LOADS; ++i) {
            const int global_row = block_row + as_col;
            const int global_col = t * BK + as_row + i * (THREADS / BM);
            As[as_row + i * (THREADS / BM)][as_col] =
                (global_row < N && global_col < N)
                ? A[global_row * N + global_col]
                : 0.0f;
        }

        // ---- Load B tile into Bs ------------------------------------------
        // Same scheme for B. Consecutive tids differ by 1 in bs_col
        // → coalesced read.
        #pragma unroll
        for (int i = 0; i < B_LOADS; ++i) {
            const int global_row = t * BK + bs_row + i * (THREADS / BN);
            const int global_col = block_col + bs_col;
            Bs[bs_row + i * (THREADS / BN)][bs_col] =
                (global_row < N && global_col < N)
                ? B[global_row * N + global_col]
                : 0.0f;
        }

        __syncthreads();

        // ---- Inner loop: register-level multiply-accumulate ---------------
        // For each k in [0, BK), load TM values from As and TN values from Bs
        // into local register arrays, then compute the TM×TN outer product.
        //
        // Total ops per outer-loop iteration:
        //   Loads:  BK * (TM + TN) = 16 * 16 = 256  SMEM reads per thread
        //   FMAs:   BK * TM * TN   = 16 * 64 = 1024 FMAs per thread
        //   AI:     1024 / 256 = 4 FLOP per SMEM read  (8× better than K2)

        #pragma unroll
        for (int k = 0; k < BK; ++k) {

            // Load this thread's TM rows of As into registers
            float a_reg[TM];
            #pragma unroll
            for (int m = 0; m < TM; ++m)
                a_reg[m] = As[k][thread_row * TM + m];

            // Load this thread's TN cols of Bs into registers
            float b_reg[TN];
            #pragma unroll
            for (int n = 0; n < TN; ++n)
                b_reg[n] = Bs[k][thread_col * TN + n];

            // Outer product: 64 independent FMAs — all from registers
            #pragma unroll
            for (int m = 0; m < TM; ++m)
                #pragma unroll
                for (int n = 0; n < TN; ++n)
                    acc[m][n] += a_reg[m] * b_reg[n];
        }

        __syncthreads();
    }

    // ---- Write TM×TN results to global C ----------------------------------
    // Each thread writes 64 elements. Access is coalesced: threads in the
    // same warp (consecutive thread_col) write consecutive columns.
    #pragma unroll
    for (int m = 0; m < TM; ++m) {
        const int row = block_row + thread_row * TM + m;
        #pragma unroll
        for (int n = 0; n < TN; ++n) {
            const int col = block_col + thread_col * TN + n;
            if (row < N && col < N)
                C[row * N + col] = acc[m][n];
        }
    }
}

// ---------------------------------------------------------------------------
// Benchmark helper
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
    printf("  %-30s  %8.3f ms   %6.3f TFLOP/s  (%5.1f%% of peak)\n",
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

    printf("Tile config : BM=%d BN=%d BK=%d TM=%d TN=%d\n",
           BM, BN, BK, TM, TN);
    printf("Threads/block: %d  |  SMEM/block: %zu KB\n",
           THREADS,
           (BK * BM + BK * BN) * sizeof(float) / 1024);
    printf("Register accumulators/thread: %d\n\n", TM * TN);

    // ---- Host data ---------------------------------------------------------
    std::vector<float> h_A(N*N), h_B(N*N), h_C(N*N), h_ref(N*N);
    for (int i = 0; i < N * N; ++i) {
        h_A[i] = (float)(rand() % 10) / 10.0f - 0.5f;
        h_B[i] = (float)(rand() % 10) / 10.0f - 0.5f;
    }

    // ---- Device data -------------------------------------------------------
    float *d_A{}, *d_B{}, *d_C{}, *d_ref{};
    CUDA_CHECK(cudaMalloc(&d_A,   N*N*sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_B,   N*N*sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_C,   N*N*sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ref, N*N*sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), N*N*sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), N*N*sizeof(float), cudaMemcpyHostToDevice));

    // ---- cuBLAS reference --------------------------------------------------
    cublasHandle_t handle;
    CUBLAS_CHECK(cublasCreate(&handle));
    const float alpha = 1.0f, beta = 0.0f;
    CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                             N, N, N, &alpha,
                             d_B, N, d_A, N, &beta, d_ref, N));
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_ref.data(), d_ref, N*N*sizeof(float),
                          cudaMemcpyDeviceToHost));

    // ---- Grids -------------------------------------------------------------
    dim3 block_k2(TILE_K2, TILE_K2);
    dim3 grid_k2(N / TILE_K2, N / TILE_K2);

    // K3: 1D block of THREADS=256, grid covers BM×BN output tiles
    dim3 block_k3(THREADS);
    dim3 grid_k3((N + BN - 1) / BN, (N + BM - 1) / BM);

    // ---- Correctness -------------------------------------------------------
    printf("Correctness:\n");

    auto run_k2 = [&]{ gemm_smem<<<grid_k2, block_k2>>>(d_A, d_B, d_C, N); };
    run_k2();
    CUDA_CHECK(cudaMemcpy(h_C.data(), d_C, N*N*sizeof(float), cudaMemcpyDeviceToHost));
    verify(h_ref.data(), h_C.data(), N, "K2 smem");

    auto run_k3 = [&]{ gemm_register<<<grid_k3, block_k3>>>(d_A, d_B, d_C, N); };
    run_k3();
    CUDA_CHECK(cudaMemcpy(h_C.data(), d_C, N*N*sizeof(float), cudaMemcpyDeviceToHost));
    verify(h_ref.data(), h_C.data(), N, "K3 register");

    // ---- Benchmark ---------------------------------------------------------
    printf("\nPerformance (N=%d):\n", N);
    printf("  %-30s  %8s   %14s\n", "Kernel", "Time", "Throughput");
    printf("  %-30s  %8s   %14s\n",
           "------------------------------", "--------", "--------------");

    double tf_k2      = benchmark_gemm(run_k2,  N, "K2 smem tiling");
    double tf_k3      = benchmark_gemm(run_k3,  N, "K3 register tiling");
    auto   run_cublas = [&]{
        cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                    N, N, N, &alpha, d_B, N, d_A, N, &beta, d_ref, N);
    };
    double tf_cublas  = benchmark_gemm(run_cublas, N, "cuBLAS SGEMM");

    printf("\nSpeedup K3 vs K2   : %.1f×\n",  tf_k3     / tf_k2);
    printf("cuBLAS vs K3       : %.1f×\n",    tf_cublas / tf_k3);
    printf("K3 %% of cuBLAS    : %.1f%%\n",   tf_k3     / tf_cublas * 100.0);

    CUBLAS_CHECK(cublasDestroy(handle));
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));
    CUDA_CHECK(cudaFree(d_ref));
    return 0;
}
