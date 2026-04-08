// gemm_vec4.cu  (fixed)
// Module 3: GEMM — K4 Vectorized float4 Loads (corrected SMEM store)
//
// The original K4 split float4 into 4 scalar SMEM writes, causing 4-way bank
// conflicts that more than cancelled the load benefit. This version stores
// the float4 directly into SMEM declared as float4, using a single 128-bit
// store — no bank conflicts, full vectorization benefit.
//
// Key fix:
//   Before: __shared__ float  As[BM][BK];       — scalar SMEM, split store
//   After:  __shared__ float4 As4[BM][BK/4];    — float4 SMEM, vector store
//   The compute loop casts back to float* for element-wise access.
//
// Build:
//   nvcc -O3 -arch=sm_89 -o gemm_vec4 gemm_vec4.cu -lcublas
// Run:
//   ./gemm_vec4

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <chrono>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include "../common/cuda_helpers.cuh"

// ---------------------------------------------------------------------------
// Tile dimensions
// ---------------------------------------------------------------------------
constexpr int BM = 128;
constexpr int BN = 128;
constexpr int BK = 16;
constexpr int TM = 8;
constexpr int TN = 8;
constexpr int BLOCK_X = BN / TN;   // 16
constexpr int BLOCK_Y = BM / TM;   // 16

// ---------------------------------------------------------------------------
// K3: scalar loads (reference)
// ---------------------------------------------------------------------------
__global__ void gemm_reg_tile(const float* __restrict__ A,
                               const float* __restrict__ B,
                               float*       __restrict__ C,
                               int N)
{
    __shared__ float As[BM][BK];
    __shared__ float Bs[BK][BN];

    const int thread_row = threadIdx.y;
    const int thread_col = threadIdx.x;
    const int block_row  = blockIdx.y * BM;
    const int block_col  = blockIdx.x * BN;
    const int flat       = threadIdx.y * BLOCK_X + threadIdx.x;

    float acc[TM][TN] = {};
    float regA[TM], regB[TN];

    const int as_row_stride = 256 / BK;
    const int as_load_row   = flat / BK;
    const int as_load_col   = flat % BK;
    const int bs_row_stride = 256 / BN;
    const int bs_load_row   = flat / BN;
    const int bs_load_col   = flat % BN;

    for (int t = 0; t < (N + BK - 1) / BK; ++t) {
        #pragma unroll
        for (int s = 0; s < BM; s += as_row_stride) {
            int gr = block_row + as_load_row + s, gc = t * BK + as_load_col;
            As[as_load_row + s][as_load_col] =
                (gr < N && gc < N) ? A[gr * N + gc] : 0.0f;
        }
        #pragma unroll
        for (int s = 0; s < BK; s += bs_row_stride) {
            int gr = t * BK + bs_load_row + s, gc = block_col + bs_load_col;
            Bs[bs_load_row + s][bs_load_col] =
                (gr < N && gc < N) ? B[gr * N + gc] : 0.0f;
        }
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            #pragma unroll
            for (int i = 0; i < TM; ++i) regA[i] = As[thread_row * TM + i][k];
            #pragma unroll
            for (int j = 0; j < TN; ++j) regB[j] = Bs[k][thread_col * TN + j];
            #pragma unroll
            for (int i = 0; i < TM; ++i)
                #pragma unroll
                for (int j = 0; j < TN; ++j)
                    acc[i][j] += regA[i] * regB[j];
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < TM; ++i) {
        int gr = block_row + thread_row * TM + i;
        #pragma unroll
        for (int j = 0; j < TN; ++j) {
            int gc = block_col + thread_col * TN + j;
            if (gr < N && gc < N) C[gr * N + gc] = acc[i][j];
        }
    }
}

// ---------------------------------------------------------------------------
// K4 fixed: float4 global load + float4 SMEM store (no bank conflict)
//
// SMEM declared as float4 arrays so each store is a single 128-bit write.
// The compute loop casts to float* to access individual elements — this is
// a zero-cost reinterpret at the PTX level, not an actual conversion.
//
// Load layout for As4[BM][BK/4]:
//   BM*(BK/4) = 128*4 = 512 float4 values, 256 threads → 2 each
//   Consecutive threads load consecutive float4s within a row → coalesced
//   Each float4 store hits a unique bank group → no conflict
//
// Load layout for Bs4[BK][BN/4]:
//   BK*(BN/4) = 16*32 = 512 float4 values, 256 threads → 2 each
// ---------------------------------------------------------------------------
__global__ void gemm_vec4(const float* __restrict__ A,
                           const float* __restrict__ B,
                           float*       __restrict__ C,
                           int N)
{
    // SMEM as float4 — each row stores BK/4 or BN/4 float4 values
    __shared__ float4 As4[BM][BK / 4];   // 128×4  float4s = 128×16 floats
    __shared__ float4 Bs4[BK][BN / 4];   // 16×32  float4s = 16×128 floats

    // Cast to float* for element-wise access in the compute loop
    // Reinterpret only — zero runtime overhead
    float* As = reinterpret_cast<float*>(As4);  // As[row*BK + col]
    float* Bs = reinterpret_cast<float*>(Bs4);  // Bs[row*BN + col]

    const int thread_row = threadIdx.y;
    const int thread_col = threadIdx.x;
    const int block_row  = blockIdx.y * BM;
    const int block_col  = blockIdx.x * BN;
    const int flat       = threadIdx.y * BLOCK_X + threadIdx.x;  // 0..255

    float acc[TM][TN] = {};
    float regA[TM], regB[TN];

    // ---- float4 load indices -----------------------------------------------
    // As4[BM][BK/4]: 512 float4s, 256 threads → 2 loads each
    constexpr int AS4_COLS       = BK / 4;           // 4
    constexpr int AS4_ROW_STRIDE = 256 / AS4_COLS;   // 64
    const int as_load_row = flat / AS4_COLS;          // 0..63
    const int as_load_f4  = flat % AS4_COLS;          // 0..3

    // Bs4[BK][BN/4]: 512 float4s, 256 threads → 2 loads each
    constexpr int BS4_COLS       = BN / 4;            // 32
    constexpr int BS4_ROW_STRIDE = 256 / BS4_COLS;    // 8
    const int bs_load_row = flat / BS4_COLS;           // 0..7
    const int bs_load_f4  = flat % BS4_COLS;           // 0..31

    const int num_tiles = (N + BK - 1) / BK;

    for (int t = 0; t < num_tiles; ++t) {

        // ---- Vectorized load of As -----------------------------------------
        // 2 float4 loads per thread, covering all BM=128 rows.
        // Single 128-bit SMEM store per load → no bank conflict.
        #pragma unroll
        for (int s = 0; s < BM; s += AS4_ROW_STRIDE) {
            int g_row = block_row + as_load_row + s;
            int g_col = t * BK + as_load_f4 * 4;

            float4 tmp = {};
            if (g_row < N && g_col + 3 < N) {
                tmp = reinterpret_cast<const float4*>(A)
                          [g_row * (N / 4) + (g_col / 4)];
            } else if (g_row < N) {
                tmp.x = (g_col     < N) ? A[g_row * N + g_col    ] : 0.0f;
                tmp.y = (g_col + 1 < N) ? A[g_row * N + g_col + 1] : 0.0f;
                tmp.z = (g_col + 2 < N) ? A[g_row * N + g_col + 2] : 0.0f;
                tmp.w = (g_col + 3 < N) ? A[g_row * N + g_col + 3] : 0.0f;
            }
            // Single 128-bit store into float4 SMEM — bank conflict free
            As4[as_load_row + s][as_load_f4] = tmp;
        }

        // ---- Vectorized load of Bs -----------------------------------------
        #pragma unroll
        for (int s = 0; s < BK; s += BS4_ROW_STRIDE) {
            int g_row = t * BK    + bs_load_row + s;
            int g_col = block_col + bs_load_f4  * 4;

            float4 tmp = {};
            if (g_row < N && g_col + 3 < N) {
                tmp = reinterpret_cast<const float4*>(B)
                          [g_row * (N / 4) + (g_col / 4)];
            } else if (g_row < N) {
                tmp.x = (g_col     < N) ? B[g_row * N + g_col    ] : 0.0f;
                tmp.y = (g_col + 1 < N) ? B[g_row * N + g_col + 1] : 0.0f;
                tmp.z = (g_col + 2 < N) ? B[g_row * N + g_col + 2] : 0.0f;
                tmp.w = (g_col + 3 < N) ? B[g_row * N + g_col + 3] : 0.0f;
            }
            Bs4[bs_load_row + s][bs_load_f4] = tmp;
        }

        __syncthreads();

        // ---- Compute: identical to K3 --------------------------------------
        // As/Bs are float* views of the float4 SMEM — element access unchanged.
        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            #pragma unroll
            for (int i = 0; i < TM; ++i)
                regA[i] = As[(thread_row * TM + i) * BK + k];
            #pragma unroll
            for (int j = 0; j < TN; ++j)
                regB[j] = Bs[k * BN + thread_col * TN + j];
            #pragma unroll
            for (int i = 0; i < TM; ++i)
                #pragma unroll
                for (int j = 0; j < TN; ++j)
                    acc[i][j] += regA[i] * regB[j];
        }

        __syncthreads();
    }

    // ---- Write results -----------------------------------------------------
    #pragma unroll
    for (int i = 0; i < TM; ++i) {
        int g_row = block_row + thread_row * TM + i;
        #pragma unroll
        for (int j = 0; j < TN; ++j) {
            int g_col = block_col + thread_col * TN + j;
            if (g_row < N && g_col < N)
                C[g_row * N + g_col] = acc[i][j];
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
    printf("Tile config : BM=%d BN=%d BK=%d TM=%d TN=%d\n",
           BM, BN, BK, TM, TN);
    printf("Threads/block: %d\n\n", BLOCK_X * BLOCK_Y);

    std::vector<float> h_A(N*N), h_B(N*N), h_C(N*N), h_ref(N*N);
    for (int i = 0; i < N*N; ++i) {
        h_A[i] = (float)(rand() % 10) / 10.0f - 0.5f;
        h_B[i] = (float)(rand() % 10) / 10.0f - 0.5f;
    }

    float *d_A{}, *d_B{}, *d_C{}, *d_ref{};
    CUDA_CHECK(cudaMalloc(&d_A,   N*N*sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_B,   N*N*sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_C,   N*N*sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ref, N*N*sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), N*N*sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), N*N*sizeof(float), cudaMemcpyHostToDevice));

    cublasHandle_t handle;
    CUBLAS_CHECK(cublasCreate(&handle));
    const float alpha = 1.0f, beta = 0.0f;
    CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                             N, N, N, &alpha,
                             d_B, N, d_A, N, &beta, d_ref, N));
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_ref.data(), d_ref, N*N*sizeof(float),
                          cudaMemcpyDeviceToHost));

    dim3 block_k(BLOCK_X, BLOCK_Y);
    dim3 grid_k((N + BN-1) / BN, (N + BM-1) / BM);

    printf("Correctness:\n");
    auto run_k3 = [&]{ gemm_reg_tile<<<grid_k, block_k>>>(d_A, d_B, d_C, N); };
    run_k3();
    CUDA_CHECK(cudaMemcpy(h_C.data(), d_C, N*N*sizeof(float), cudaMemcpyDeviceToHost));
    verify(h_ref.data(), h_C.data(), N, "K3 reg_tile");

    auto run_k4 = [&]{ gemm_vec4<<<grid_k, block_k>>>(d_A, d_B, d_C, N); };
    run_k4();
    CUDA_CHECK(cudaMemcpy(h_C.data(), d_C, N*N*sizeof(float), cudaMemcpyDeviceToHost));
    verify(h_ref.data(), h_C.data(), N, "K4 vec4 fixed");

    printf("\nPerformance (N=%d):\n", N);
    printf("  %-28s  %8s   %14s\n", "Kernel", "Time", "Throughput");
    printf("  %-28s  %8s   %14s\n",
           "----------------------------", "--------", "--------------");

    double tf_k3 = benchmark_gemm(run_k3, N, "K3 reg tiling");
    double tf_k4 = benchmark_gemm(run_k4, N, "K4 vec4 (fixed)");
    auto run_cublas = [&]{
        cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                    N, N, N, &alpha, d_B, N, d_A, N, &beta, d_ref, N);
    };
    double tf_cublas = benchmark_gemm(run_cublas, N, "cuBLAS SGEMM");

    printf("\nSpeedup K4 vs K3   : %.2f×\n", tf_k4    / tf_k3);
    printf("cuBLAS vs K4       : %.2f×\n",   tf_cublas / tf_k4);
    printf("K4 %% of cuBLAS    : %.1f%%\n",  tf_k4    / tf_cublas * 100.0);

    printf("\n--- Module 3 progression ---\n");
    printf("  K1 naive    :  ~2.0 TFLOP/s\n");
    printf("  K2 smem     :  ~2.7 TFLOP/s\n");
    printf("  K3 reg tile : %5.1f TFLOP/s\n", tf_k3);
    printf("  K4 vec4     : %5.1f TFLOP/s\n", tf_k4);
    printf("  cuBLAS      : %5.1f TFLOP/s\n", tf_cublas);

    CUBLAS_CHECK(cublasDestroy(handle));
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));
    CUDA_CHECK(cudaFree(d_ref));
    return 0;
}
