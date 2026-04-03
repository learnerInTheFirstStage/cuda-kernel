#include <stdio.h>
#include <cuda_runtime.h>

// ── Kernel 1: no divergence ───────────────────────────────────────────────────
// All threads in a warp take the same branch.
// threadIdx.x / 32 gives the warp index — all threads in the same warp
// get the same value, so no divergence occurs.
__global__ void no_divergence(float* data, int N)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float val = data[idx];
    if ((threadIdx.x / 32) % 2 == 0)
    {
        data[idx] = val * 2.0f;
    }
    else
    {
        data[idx] = val + 1.0f;
    }
}

// ── Kernel 2: full divergence ─────────────────────────────────────────────────
// Odd and even threads inside the same warp take different branches.
// Every warp is split 16/16 — maximum divergence.
__global__ void full_divergence(float* data, int N)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float val = data[idx];
    if (threadIdx.x % 2 == 0) data[idx] = val * 2.0f;
    else data[idx] = val + 1.0f;
}

// ── Kernel 3: worst-case divergence ──────────────────────────────────────────
// Each thread in the warp takes a unique path based on its lane index (0-31).
// The warp scheduler must serialize up to 32 distinct instruction streams.
__global__ void worst_divergence(float* data, int N)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float val = data[idx];
    int lane = threadIdx.x % 32;  // lane ID within the warp (0 - 31)

    // 32 distinct branches — one per lane
    if      (lane == 0)  { data[idx] = val + 0.0f; }
    else if (lane == 1)  { data[idx] = val + 1.0f; }
    else if (lane == 2)  { data[idx] = val + 2.0f; }
    else if (lane == 3)  { data[idx] = val + 3.0f; }
    else if (lane == 4)  { data[idx] = val + 4.0f; }
    else if (lane == 5)  { data[idx] = val + 5.0f; }
    else if (lane == 6)  { data[idx] = val + 6.0f; }
    else if (lane == 7)  { data[idx] = val + 7.0f; }
    else if (lane == 8)  { data[idx] = val + 8.0f; }
    else if (lane == 9)  { data[idx] = val + 9.0f; }
    else if (lane == 10) { data[idx] = val + 10.0f; }
    else if (lane == 11) { data[idx] = val + 11.0f; }
    else if (lane == 12) { data[idx] = val + 12.0f; }
    else if (lane == 13) { data[idx] = val + 13.0f; }
    else if (lane == 14) { data[idx] = val + 14.0f; }
    else if (lane == 15) { data[idx] = val + 15.0f; }
    else if (lane == 16) { data[idx] = val + 16.0f; }
    else if (lane == 17) { data[idx] = val + 17.0f; }
    else if (lane == 18) { data[idx] = val + 18.0f; }
    else if (lane == 19) { data[idx] = val + 19.0f; }
    else if (lane == 20) { data[idx] = val + 20.0f; }
    else if (lane == 21) { data[idx] = val + 21.0f; }
    else if (lane == 22) { data[idx] = val + 22.0f; }
    else if (lane == 23) { data[idx] = val + 23.0f; }
    else if (lane == 24) { data[idx] = val + 24.0f; }
    else if (lane == 25) { data[idx] = val + 25.0f; }
    else if (lane == 26) { data[idx] = val + 26.0f; }
    else if (lane == 27) { data[idx] = val + 27.0f; }
    else if (lane == 28) { data[idx] = val + 28.0f; }
    else if (lane == 29) { data[idx] = val + 29.0f; }
    else if (lane == 30) { data[idx] = val + 30.0f; }
    else                 { data[idx] = val + 31.0f; }
}

// ── benchmark helper ──────────────────────────────────────────────────────────
float run_benchmark(void (*kernel)(float*, int),
                    float* d_data, float* h_data,
                    int N, int blocks, int threads, int runs)
{
    // reset device data before each kernel test
    cudaMemcpy(d_data, h_data, N * sizeof(float), cudaMemcpyHostToDevice);

    // warmup
    kernel<<<blocks, threads>>>(d_data, N);
    cudaDeviceSynchronize();

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    for (int i = 0; i < runs; ++ i)
    {
        kernel<<<blocks, threads>>>(d_data, N);
    }
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms;
    cudaEventElapsedTime(&ms, start, stop);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    return ms / runs;
}

int main()
{
    const int N = 1 << 24;  // 16M elements
    const int THREADS = 256;
    const int BLOCKS = (N + THREADS - 1) / THREADS;
    const int RUNS = 20;

    // allocate and initialize host data
    float* h_data = (float*)malloc(N * sizeof(float));
    for (int i = 0; i < N; ++ i) h_data[i] = 1.0f;

    float* d_data;
    cudaMalloc(&d_data, N * sizeof(float));

    printf("Warp divergence benchmark — N=%d, blocks=%d, threads=%d\n\n",
           N, BLOCKS, THREADS);
    printf("%-28s %10s %12s\n", "kernel", "time(ms)", "slowdown");
    printf("%-28s %10s %12s\n", "------", "--------", "--------");

    float t_no   = run_benchmark(no_divergence,   d_data, h_data, N, BLOCKS, THREADS, RUNS);
    float t_full = run_benchmark(full_divergence,  d_data, h_data, N, BLOCKS, THREADS, RUNS);
    float t_worst= run_benchmark(worst_divergence, d_data, h_data, N, BLOCKS, THREADS, RUNS);

    printf("%-28s %10.3f %11.2fx\n", "no_divergence",    t_no,    1.0f);
    printf("%-28s %10.3f %11.2fx\n", "full_divergence",  t_full,  t_full  / t_no);
    printf("%-28s %10.3f %11.2fx\n", "worst_divergence", t_worst, t_worst / t_no);

    printf("\nNote: 'no_divergence' baseline — different warps take\n");
    printf("different branches, but each warp is internally uniform.\n");

    cudaFree(d_data);
    free(h_data);
    return 0;
}