#include "warp_divergence_final.cuh"
#include <cmath>

// ── helper: compute-heavy branch body ────────────────────────────────────────
// __device__ inline keeps this in registers, no function call overhead
template <bool positive>
__device__ inline float heavy_compute(float val) {
    // if constexpr: branch resolved at compile time, zero runtime overhead
    if constexpr (positive) {
        for (int i = 0; i < ITERS; i++) val = val * 1.0001f + 0.0001f;
    } else {
        for (int i = 0; i < ITERS; i++) val = val * 0.9999f - 0.0001f;
    }
    return val;
}

// ── Kernel 1: no divergence ───────────────────────────────────────────────────
// Branch decided by warp index — uniform within each warp.
__global__ void k_no_divergence(const float* __restrict__ in,
                                 float* __restrict__ out, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float val  = in[idx];
    int   warp = threadIdx.x / WARP_SIZE;  // same for all 32 threads in warp
    out[idx]   = (warp % 2 == 0) ? heavy_compute<true>(val)
                                  : heavy_compute<false>(val);
}

// ── Kernel 2: full divergence (50/50 split per warp) ─────────────────────────
// Even lanes go one way, odd lanes the other — every warp is split.
__global__ void k_full_divergence(const float* __restrict__ in,
                                   float* __restrict__ out, int N) {
    int idx  = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float val  = in[idx];
    int   lane = threadIdx.x % WARP_SIZE;
    out[idx]   = (lane % 2 == 0) ? heavy_compute<true>(val)
                                  : heavy_compute<false>(val);
}

// ── Kernel 3: data-dependent, divergence-free by construction ────────────────
// All threads in a warp read consecutive idx values.
// Input is designed so consecutive elements share the same branch.
__global__ void k_data_nodivergence(const float* __restrict__ in,
                                     float* __restrict__ out, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float val = in[idx];
    // val is either 0.0 or 1.0 in blocks of WARP_SIZE — warp-uniform
    out[idx]  = (val > 0.5f) ? heavy_compute<true>(val)
                              : heavy_compute<false>(val);
}

// ── Kernel 4: data-dependent divergence ──────────────────────────────────────
// Fixed threshold = 0.5 for all lanes.
// Divergence is controlled purely by whether consecutive elements
// within a warp straddle the threshold.
__global__ void k_data_divergence(const float* __restrict__ in,
                                   float* __restrict__ out, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float val = in[idx];
    // fixed threshold — branch outcome depends only on input data
    out[idx] = (val > 0.5f) ? heavy_compute<true>(val)
                             : heavy_compute<false>(val);
}

// ── data builders ─────────────────────────────────────────────────────────────
// Build input that makes k_data_nodivergence warp-uniform:
// blocks of WARP_SIZE elements all get the same value (0 or 1)
void build_blocky_data(float* h, int N) {
    for (int i = 0; i < N; i++) {
        int block = i / WARP_SIZE;
        h[i] = (block % 2 == 0) ? 0.0f : 1.0f;
    }
}

// interleaved: within each warp, even lanes get 0.25 (false branch),
// odd lanes get 0.75 (true branch) -> 16/16 split -> maximum divergence
void build_interleaved_data(float* h, int N) {
    for (int i = 0; i < N; i++) {
        int lane = i % WARP_SIZE;
        h[i] = (lane % 2 == 0) ? 0.25f : 0.75f;
    }
}

int main() {
    const int N      = 1 << 22;  // 4M — smaller because compute is heavy now
    const int BLOCKS = (N + THREADS - 1) / THREADS;

    printf("=== Warp Divergence Benchmark ===\n");
    printf("N=%d  threads=%d  iters_per_branch=%d\n\n", N, THREADS, ITERS);

    // --- experiment 1: structural divergence ---------------------------------
    printf("-- Experiment 1: structural divergence (branch on thread index) --\n");

    float* h_in = new float[N];
    for (int i = 0; i < N; i++) h_in[i] = 0.5f;

    float *d_in, *d_out;
    CUDA_CHECK(cudaMalloc(&d_in,  N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, N * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_in, h_in, N * sizeof(float),
                          cudaMemcpyHostToDevice));

    float t_no   = benchmark(k_no_divergence,   d_in, d_out, N, BLOCKS, THREADS);
    float t_full = benchmark(k_full_divergence,  d_in, d_out, N, BLOCKS, THREADS);

    std::vector<BenchResult> results1 = {
        {"k_no_divergence   (warp-uniform)", t_no,   1.0f},
        {"k_full_divergence (50/50 split)",  t_full, t_full / t_no},
    };
    print_results(results1);
    printf("\n  Theoretical max slowdown for 50/50 split: 2.00x\n");

    // --- experiment 2: data-dependent divergence -----------------------------
    printf("\n-- Experiment 2: same kernel, same code, different input layout --\n");

    // input A: blocky — all 32 threads in a warp see the same value
    // entire warp takes one branch -> no divergence
    build_blocky_data(h_in, N);
    for (int i = 0; i < N; i++) h_in[i] = (h_in[i] > 0.5f) ? 0.75f : 0.25f;
    CUDA_CHECK(cudaMemcpy(d_in, h_in, N * sizeof(float),
                          cudaMemcpyHostToDevice));
    float t_nodiv = benchmark(k_data_divergence,
                               d_in, d_out, N, BLOCKS, THREADS);

    // input B: interleaved — even/odd lanes within each warp get different values
    // every warp splits 16/16 -> maximum divergence
    build_interleaved_data(h_in, N);
    CUDA_CHECK(cudaMemcpy(d_in, h_in, N * sizeof(float),
                          cudaMemcpyHostToDevice));
    float t_div = benchmark(k_data_divergence,
                             d_in, d_out, N, BLOCKS, THREADS);

    std::vector<BenchResult> results2 = {
        {"k_data_divergence (blocky     -> no div)",  t_nodiv, 1.0f},
        {"k_data_divergence (interleaved-> 16/16 div)", t_div, t_div / t_nodiv},
    };
    print_results(results2);
    printf("\n  Same kernel, same code — divergence controlled by data layout.\n");
    printf("  Interleaved data forces every warp to serialize two branches.\n");
    printf("  In ML: token padding masks cause exactly this pattern.\n");

    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_out));
    delete[] h_in;
    return 0;
}