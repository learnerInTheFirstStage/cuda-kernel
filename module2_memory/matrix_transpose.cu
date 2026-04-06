// matrix_transpose.cu
// author: Allen Guo
// Module 2: Memory Access Patterns
// Compares naive vs shared-memory vs bank-conflict-free matrix transpose.
// Measures effective bandwidth and compares against a copy kernel ceiling.
//
// Build:
//   nvcc -O3 -arch=sm_89 -o matrix_transpose matrix_transpose.cu
// Run:
//   ./matrix_transpose
// Profile:
//   ncu --metrics l1tex__t_bytes_pipe_lsu_mem_global_op_ld.sum,\
//       l1tex__t_bytes_pipe_lsu_mem_global_op_st.sum,\
//       l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum,\
//       smsp__sass_average_data_bytes_per_sector_mem_global_op_ld.pct \
//       ./matrix_transpose

#include <cstdio>
#include <cstdlib>
#include <vector>
#include <chrono>
#include <cmath>
#include <cuda_runtime.h>

// ---------------------------------------------------------------------------
// Error-checking macro
// ---------------------------------------------------------------------------
#include "../common/cuda_helpers.cuh"

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------
constexpr int TILE_DIM   = 32;   // tile side length — matches warp size
constexpr int BLOCK_ROWS = 8;    // threads per block in Y; 32*8 = 256 threads

// ---------------------------------------------------------------------------
// Kernel 0: copy — baseline bandwidth ceiling
//   Both read and write are coalesced.  This is the best we can do for a
//   purely memory-bound kernel on this matrix size.
// ---------------------------------------------------------------------------
__global__ void copy_kernel(const float* __restrict__ in,
                             float*       __restrict__ out,
                             int rows, int cols)
{
    // Each block handles a TILE_DIM × TILE_DIM tile; BLOCK_ROWS threads
    // process TILE_DIM rows of that tile, each thread touching one element
    // per inner loop iteration (stride = BLOCK_ROWS rows).
    const int x = blockIdx.x * TILE_DIM + threadIdx.x;
    const int y = blockIdx.y * TILE_DIM + threadIdx.y;

    for (int j = 0; j < TILE_DIM; j += BLOCK_ROWS) {
        if (x < cols && (y + j) < rows)
            out[(y + j) * cols + x] = in[(y + j) * cols + x];
    }
}

// ---------------------------------------------------------------------------
// Kernel 1: naive transpose
//   Read is coalesced (threads in a warp read consecutive columns of a row).
//   Write is NOT coalesced (threads write to consecutive rows of a column,
//   which are separated by `rows` elements in memory).
// ---------------------------------------------------------------------------
__global__ void transpose_naive(const float* __restrict__ in,
                                 float*       __restrict__ out,
                                 int rows, int cols)
{
    const int x = blockIdx.x * TILE_DIM + threadIdx.x;  // column in input
    const int y = blockIdx.y * TILE_DIM + threadIdx.y;  // row in input

    for (int j = 0; j < TILE_DIM; j += BLOCK_ROWS) {
        if (x < cols && (y + j) < rows)
            out[x * rows + (y + j)] = in[(y + j) * cols + x];
        //         ^^^^^^^^^^^^^^^^^^^
        //         column-major write → stride = rows, one cache line per thread
    }
}

// ---------------------------------------------------------------------------
// Kernel 2: shared-memory transpose (may have bank conflicts)
//   1. Each block loads a TILE_DIM×TILE_DIM chunk from global mem with a
//      coalesced read into shared memory.
//   2. After __syncthreads(), the block writes the transposed tile back to
//      global mem with a coalesced write.
//   Bank conflict: when writing columns of smem (step 2 read), threads in a
//   warp access smem[0..31][threadIdx.x], which all map to the same bank
//   (bank = col % 32), causing a 32-way conflict.
// ---------------------------------------------------------------------------
__global__ void transpose_smem(const float* __restrict__ in,
                                float*       __restrict__ out,
                                int rows, int cols)
{
    __shared__ float tile[TILE_DIM][TILE_DIM];  // no padding → possible conflicts

    int x = blockIdx.x * TILE_DIM + threadIdx.x;
    int y = blockIdx.y * TILE_DIM + threadIdx.y;

    // Step 1: coalesced global load into shared mem
    for (int j = 0; j < TILE_DIM; j += BLOCK_ROWS) {
        if (x < cols && (y + j) < rows)
            tile[threadIdx.y + j][threadIdx.x] = in[(y + j) * cols + x];
    }
    __syncthreads();

    // Recalculate indices for the transposed output tile
    x = blockIdx.y * TILE_DIM + threadIdx.x;   // output column
    y = blockIdx.x * TILE_DIM + threadIdx.y;   // output row

    // Step 2: read from shared mem column-wise → bank conflict here
    //         write to global mem row-wise → coalesced
    for (int j = 0; j < TILE_DIM; j += BLOCK_ROWS) {
        if (x < rows && (y + j) < cols)
            out[(y + j) * rows + x] = tile[threadIdx.x][threadIdx.y + j];
        //                                  ^^^^^^^^^^^^^^^^^^^^^^^^^^^
        //                                  column access in smem → bank conflicts
    }
}

// ---------------------------------------------------------------------------
// Kernel 3: bank-conflict-free transpose
//   Identical to kernel 2 except the shared memory tile is padded by 1 column.
//   With TILE_DIM=32 elements per row, elements in a column are at stride
//   (TILE_DIM+1)=33 floats apart, so column elements map to banks
//     0, 33%32=1, 66%32=2, ...  — all distinct → no conflicts.
// ---------------------------------------------------------------------------
__global__ void transpose_no_conflict(const float* __restrict__ in,
                                       float*       __restrict__ out,
                                       int rows, int cols)
{
    // Padding: TILE_DIM+1 columns eliminates the bank-conflict pattern.
    __shared__ float tile[TILE_DIM][TILE_DIM + 1];

    int x = blockIdx.x * TILE_DIM + threadIdx.x;
    int y = blockIdx.y * TILE_DIM + threadIdx.y;

    for (int j = 0; j < TILE_DIM; j += BLOCK_ROWS) {
        if (x < cols && (y + j) < rows)
            tile[threadIdx.y + j][threadIdx.x] = in[(y + j) * cols + x];
    }
    __syncthreads();

    x = blockIdx.y * TILE_DIM + threadIdx.x;
    y = blockIdx.x * TILE_DIM + threadIdx.y;

    for (int j = 0; j < TILE_DIM; j += BLOCK_ROWS) {
        if (x < rows && (y + j) < cols)
            out[(y + j) * rows + x] = tile[threadIdx.x][threadIdx.y + j];
    }
}

// ---------------------------------------------------------------------------
// Correctness check: compare device output against CPU transpose
// ---------------------------------------------------------------------------
static bool verify(const float* h_ref, const float* h_out,
                   int n, const char* label)
{
    for (int i = 0; i < n; ++i) {
        if (std::abs(h_ref[i] - h_out[i]) > 1e-5f) {
            fprintf(stderr, "FAIL [%s] at index %d: ref=%.4f got=%.4f\n",
                    label, i, h_ref[i], h_out[i]);
            return false;
        }
    }
    printf("  PASS [%s]\n", label);
    return true;
}

// ---------------------------------------------------------------------------
// Benchmark helper
//   Runs `kernel` for WARMUP+REPS iterations, measures wall-clock time,
//   computes effective bandwidth: 2 × N × N × sizeof(float) / seconds.
//   Factor 2 because every element is read once AND written once.
// ---------------------------------------------------------------------------
template<typename KernelFn>
static double benchmark(KernelFn kernel, dim3 grid, dim3 block,
                        int rows, int cols, const char* label,
                        int warmup = 5, int reps = 20)
{
    // Warmup — fills pipeline, avoids first-call overhead
    for (int i = 0; i < warmup; ++i) kernel();
    CUDA_CHECK(cudaDeviceSynchronize());

    auto t0 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < reps; ++i) kernel();
    CUDA_CHECK(cudaDeviceSynchronize());
    auto t1 = std::chrono::high_resolution_clock::now();

    double ms  = std::chrono::duration<double, std::milli>(t1 - t0).count()
                 / reps;
    // Effective bandwidth in GB/s
    double bw  = 2.0 * rows * cols * sizeof(float) / (ms * 1e-3) / 1e9;

    printf("  %-30s  %7.3f ms   %6.1f GB/s\n", label, ms, bw);
    return bw;
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------
int main()
{
    // Matrix dimensions: must be multiples of TILE_DIM for clean tiling.
    // 4096×4096 floats = 64 MB → large enough to saturate bandwidth.
    constexpr int ROWS = 4096;
    constexpr int COLS = 4096;
    constexpr int N    = ROWS * COLS;

    // Print device info
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("Device: %s  |  SM count: %d  |  Shared mem/SM: %zu KB\n",
           prop.name, prop.multiProcessorCount,
           prop.sharedMemPerMultiprocessor / 1024);
    printf("Peak mem BW: %.0f GB/s\n\n",
           2.0 * prop.memoryClockRate * 1e3 *
           (prop.memoryBusWidth / 8) / 1e9);

    // ---- Host allocation ----------------------------------------------------
    std::vector<float> h_in(N), h_ref(N), h_out(N);
    for (int i = 0; i < N; ++i) h_in[i] = static_cast<float>(i);

    // CPU reference transpose
    for (int r = 0; r < ROWS; ++r)
        for (int c = 0; c < COLS; ++c)
            h_ref[c * ROWS + r] = h_in[r * COLS + c];

    // ---- Device allocation --------------------------------------------------
    float *d_in{}, *d_out{};
    CUDA_CHECK(cudaMalloc(&d_in,  N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, N * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), N * sizeof(float),
                          cudaMemcpyHostToDevice));

    // ---- Grid / block config ------------------------------------------------
    // Each block covers a TILE_DIM×TILE_DIM region with TILE_DIM×BLOCK_ROWS
    // threads (32×8 = 256).
    dim3 block(TILE_DIM, BLOCK_ROWS);
    dim3 grid((COLS + TILE_DIM - 1) / TILE_DIM,
              (ROWS + TILE_DIM - 1) / TILE_DIM);

    printf("Grid: (%d, %d)  Block: (%d, %d)\n\n",
           grid.x, grid.y, block.x, block.y);

    // ---- Correctness checks -------------------------------------------------
    printf("Correctness:\n");

    auto run_naive = [&]{ transpose_naive<<<grid, block>>>(d_in, d_out, ROWS, COLS); };
    run_naive();
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, N * sizeof(float),
                          cudaMemcpyDeviceToHost));
    verify(h_ref.data(), h_out.data(), N, "naive");

    auto run_smem = [&]{ transpose_smem<<<grid, block>>>(d_in, d_out, ROWS, COLS); };
    run_smem();
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, N * sizeof(float),
                          cudaMemcpyDeviceToHost));
    verify(h_ref.data(), h_out.data(), N, "smem");

    auto run_nc = [&]{ transpose_no_conflict<<<grid, block>>>(d_in, d_out, ROWS, COLS); };
    run_nc();
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, N * sizeof(float),
                          cudaMemcpyDeviceToHost));
    verify(h_ref.data(), h_out.data(), N, "no_conflict");

    auto run_copy = [&]{ copy_kernel<<<grid, block>>>(d_in, d_out, ROWS, COLS); };
    // copy output is not transposed, just verify it matches input
    run_copy();
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, N * sizeof(float),
                          cudaMemcpyDeviceToHost));
    bool copy_ok = true;
    for (int i = 0; i < N && copy_ok; ++i)
        if (std::abs(h_in[i] - h_out[i]) > 1e-5f) copy_ok = false;
    printf("  %s [copy]\n\n", copy_ok ? "PASS" : "FAIL");

    // ---- Bandwidth benchmark ------------------------------------------------
    printf("Bandwidth (matrix %dx%d, %.0f MB):\n", ROWS, COLS,
           2.0 * N * sizeof(float) / 1e6);
    printf("  %-30s  %9s   %9s\n", "Kernel", "Time", "Bandwidth");
    printf("  %-30s  %9s   %9s\n",
           "------------------------------", "---------", "---------");

    double bw_copy  = benchmark(run_copy,  grid, block, ROWS, COLS, "copy (ceiling)");
    double bw_naive = benchmark(run_naive, grid, block, ROWS, COLS, "naive");
    double bw_smem  = benchmark(run_smem,  grid, block, ROWS, COLS, "smem (with conflicts)");
    double bw_nc    = benchmark(run_nc,    grid, block, ROWS, COLS, "no_conflict (padded)");

    printf("\nEfficiency vs copy ceiling:\n");
    printf("  naive        : %5.1f%%\n", 100.0 * bw_naive / bw_copy);
    printf("  smem         : %5.1f%%\n", 100.0 * bw_smem  / bw_copy);
    printf("  no_conflict  : %5.1f%%\n", 100.0 * bw_nc    / bw_copy);

    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_out));
    return 0;
}
