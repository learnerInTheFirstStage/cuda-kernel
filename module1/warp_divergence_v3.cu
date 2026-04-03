#include <stdio.h>
#include <cuda_runtime.h>

// ── Kernel 1: no divergence ───────────────────────────────────────────────────
// Branch decided by warp index — all threads in a warp take the same path.
__global__ void no_divergence(const float* __restrict__ in,
                               float* __restrict__ out, int N) {
    int idx  = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float val = in[idx];
    // threadIdx.x / 32 is identical for all threads in a warp
    if ((threadIdx.x / 32) % 2 == 0) {
        // simulate non-trivial work: repeated multiply-add
        for (int i = 0; i < 2000; i++) val = val * 1.01f + 0.01f;
    } else {
        for (int i = 0; i < 2000; i++) val = val * 0.99f - 0.01f;
    }
    out[idx] = val;
}

// ── Kernel 2: full divergence ─────────────────────────────────────────────────
// Branch decided by thread index — splits every warp 16/16.
__global__ void full_divergence(const float* __restrict__ in,
                                 float* __restrict__ out, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float val = in[idx];
    // odd/even split inside every warp
    if (threadIdx.x % 2 == 0) {
        for (int i = 0; i < 2000; i++) val = val * 1.01f + 0.01f;
    } else {
        for (int i = 0; i < 2000; i++) val = val * 0.99f - 0.01f;
    }
    out[idx] = val;
}

// ── Kernel 3: data-dependent divergence ───────────────────────────────────────
// Branch driven by runtime input values — compiler cannot predict or optimize.
// This is the most realistic divergence scenario.
__global__ void data_divergence(const float* __restrict__ in,
                                 float* __restrict__ out, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float val = in[idx];
    // branch depends on actual data value — unknown at compile time
    if (val > 0.5f) {
        for (int i = 0; i < 2000; i++) val = val * 1.01f + 0.01f;
    } else {
        for (int i = 0; i < 2000; i++) val = val * 0.99f - 0.01f;
    }
    out[idx] = val;
}

// ── Kernel 4: worst-case data-dependent divergence ────────────────────────────
// Every thread in a warp potentially takes a different path.
// Branch count = 32, driven by per-thread input data.
__global__ void worst_divergence(const float* __restrict__ in,
                                  float* __restrict__ out, int N) {
    int idx  = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float val = in[idx];
    int   lane = threadIdx.x % 32;

    // each lane has a unique threshold driven by input — not predictable
    float threshold = (float)lane / 32.0f;
    if (val > threshold) {
        for (int i = 0; i < 2000; i++) val = val * 1.01f + 0.01f;
    } else {
        for (int i = 0; i < 2000; i++) val = val * 0.99f - 0.01f;
    }
    out[idx] = val;
}

// ── benchmark helper ──────────────────────────────────────────────────────────
typedef void (*KernelFn)(const float*, float*, int);

float run_benchmark(KernelFn kernel, const float* d_in, float* d_out,
                    int N, int blocks, int threads, int runs) {
    // warmup
    kernel<<<blocks, threads>>>(d_in, d_out, N);
    cudaDeviceSynchronize();

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    for (int i = 0; i < runs; i++) {
        kernel<<<blocks, threads>>>(d_in, d_out, N);
    }
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms;
    cudaEventElapsedTime(&ms, start, stop);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    return ms / runs;
}

int main() {
    const int N       = 1 << 24;
    const int THREADS = 256;
    const int BLOCKS  = (N + THREADS - 1) / THREADS;
    const int RUNS    = 20;

    // initialize with values uniformly spread across [0, 1)
    // so roughly half threads go each branch in data_divergence,
    // and all 32 thresholds are crossed in worst_divergence
    float* h_in = (float*)malloc(N * sizeof(float));
    for (int i = 0; i < N; i++) h_in[i] = (float)(i % 1000) / 1000.0f;

    float *d_in, *d_out;
    cudaMalloc(&d_in,  N * sizeof(float));
    cudaMalloc(&d_out, N * sizeof(float));
    cudaMemcpy(d_in, h_in, N * sizeof(float), cudaMemcpyHostToDevice);

    printf("Warp divergence benchmark v2 — N=%d\n", N);
    printf("Each branch does 16 iterations of multiply-add (compute-bound)\n\n");
    printf("%-32s %10s %12s\n", "kernel", "time(ms)", "slowdown");
    printf("%-32s %10s %12s\n", "------", "--------", "--------");

    float t[4];
    t[0] = run_benchmark(no_divergence,   d_in, d_out, N, BLOCKS, THREADS, RUNS);
    t[1] = run_benchmark(full_divergence,  d_in, d_out, N, BLOCKS, THREADS, RUNS);
    t[2] = run_benchmark(data_divergence,  d_in, d_out, N, BLOCKS, THREADS, RUNS);
    t[3] = run_benchmark(worst_divergence, d_in, d_out, N, BLOCKS, THREADS, RUNS);

    const char* names[] = {
        "no_divergence (warp-uniform)",
        "full_divergence (50/50 split)",
        "data_divergence (runtime val)",
        "worst_divergence (32 paths)"
    };
    for (int i = 0; i < 4; i++) {
        printf("%-32s %10.3f %11.2fx\n", names[i], t[i], t[i] / t[0]);
    }

    printf("\nExpected: slowdown grows from no_ -> full_ -> worst_\n");
    printf("If not, check PTX — compiler may have optimized branches away.\n");

    cudaFree(d_in);
    cudaFree(d_out);
    free(h_in);
    return 0;
}