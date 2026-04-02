#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>

// __global__ means this function runs on GPU, called from CPU
// each thread handles one element
__global__ void vector_add(const float* A, const float* B, float* C, int N)
{
    // blockIdx.x  = index of current block in the grid
    // blockDim.x  = number of threads per block
    // threadIdx.x = index of current thread within its block
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < N) C[idx] = A[idx] + B[idx];
}

float benchmark(float* d_A, float* d_B, float* d_C, int N,
                int threads_per_block, int runs) {
    int blocks = (N + threads_per_block - 1) / threads_per_block;

    // warmup
    vector_add<<<blocks, threads_per_block>>>(d_A, d_B, d_C, N);
    cudaDeviceSynchronize();

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    for (int i = 0; i < runs; i++) {
        vector_add<<<blocks, threads_per_block>>>(d_A, d_B, d_C, N);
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
    const int N = 1 << 24;
    const size_t bytes = N * sizeof(float);
    const float PEAK_BW = 504.0f;  // RTX 4070 Ti GB/s
    const int RUNS = 20;

    float *h_A = (float*)malloc(bytes);
    float *h_B = (float*)malloc(bytes);
    for (int i = 0; i < N; i++) { h_A[i] = 1.0f; h_B[i] = 2.0f; }

    float *d_A, *d_B, *d_C;
    cudaMalloc(&d_A, bytes);
    cudaMalloc(&d_B, bytes);
    cudaMalloc(&d_C, bytes);
    cudaMemcpy(d_A, h_A, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, bytes, cudaMemcpyHostToDevice);

    // test a range of block sizes — must be a multiple of 32 (warp size)
    int block_sizes[] = {32, 64, 128, 256, 512, 1024};
    int num_configs = sizeof(block_sizes) / sizeof(block_sizes[0]);

    printf("%-18s %-10s %-16s %-12s\n",
           "threads_per_block", "blocks", "bandwidth(GB/s)", "util%");
    printf("%-18s %-10s %-16s %-12s\n",
           "-----------------", "------", "---------------", "-----");

    for (int i = 0; i < num_configs; i++) {
        int tpb = block_sizes[i];
        int blocks = (N + tpb - 1) / tpb;
        float avg_ms = benchmark(d_A, d_B, d_C, N, tpb, RUNS);
        float bw = (3.0f * bytes) / (avg_ms * 1e-3f) / 1e9f;
        printf("%-18d %-10d %-16.1f %-12.1f\n",
               tpb, blocks, bw, bw / PEAK_BW * 100.0f);
    }

    cudaFree(d_A); cudaFree(d_B); cudaFree(d_C);
    free(h_A); free(h_B);
    return 0;
}