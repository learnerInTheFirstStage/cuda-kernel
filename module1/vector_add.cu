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

// CUDA event timer - more accurate than CPU-side timing
float measure_ms(cudaEvent_t start, cudaEvent_t stop)
{
    float ms;
    cudaEventElapsedTime(&ms, start, stop);
    return ms;
}

int main()
{
    const int N = 1 << 24;  // 16M elements
    const size_t bytes = N * sizeof(float);

    printf("Vector size: %d elements (%.1f MB each)\n", N, bytes / 1e6);

    // 1. Allocate and initialize host memory
    float *h_A = (float*)malloc(bytes);
    float *h_B = (float*)malloc(bytes);
    float *h_C = (float*)malloc(bytes);

    for (int i = 0; i < N; i ++ )
    {
        h_A[i] = 1.0f;
        h_B[i] = 2.0f;
    }

    // 2. Allocate device memory
    float *d_A, *d_B, *d_C;
    cudaMalloc(&d_A, bytes);
    cudaMalloc(&d_B, bytes);
    cudaMalloc(&d_C, bytes);

    // 3. Copy data from host to device
    cudaMemcpy(d_A, h_A, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, bytes, cudaMemcpyHostToDevice);

    // 4. Configure and launch Kernel
    // 256 threads per block (8 warps)
    int threads_per_block = 256;
    int blocks = (N + threads_per_block - 1) / threads_per_block;

    printf("Launch config: %d blocks x %d threads = %d total threads\n", 
        blocks, threads_per_block, blocks * threads_per_block);
    
    // warmup run - first launch has extra overhead
    vector_add<<<blocks, threads_per_block>>>(d_A, d_B, d_C, N);
    cudaDeviceSynchronize();

    // timed runs: average over 10 iterations
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    const int RUNS = 10;
    cudaEventRecord(start);
    for (int i = 0; i < RUNS; i++)
    {
        vector_add<<<blocks, threads_per_block>>>(d_A, d_B, d_C, N);
    }
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float avg_ms = measure_ms(start, stop) / RUNS;

    // 5. Compute effective memory bandwidth
    // vector_add does: 2 reads (A, B) + 1 write (C) = 3 * bytes;
    float bandwidth_GB = (3.0f * bytes) / (avg_ms * 1e-3) / 1e9;

    printf("\nResults:\n");
    printf("  Average time:     %.3f ms\n", avg_ms);
    printf("  Memory bandwidth: %.1f GB/s\n", bandwidth_GB);
    // RTX 4070 Ti theoretical peak bandwidth: ~504 GB/s
    printf("  Bandwidth util:    %.1f%%\n", bandwidth_GB / 504.0f * 100.0f);

    // 6. Verify correctness
    cudaMemcpy(h_C, d_C, bytes, cudaMemcpyDeviceToHost);
    bool correct = true;
    for (int i = 0; i < N; i++)
    {
        if (h_C[i] != 3.0f) { correct = false; break; };
    }
    printf("  Correctness:       %s\n", correct ? "PASS" : "FAIL");

    // 7. cleanup
    cudaFree(d_A); cudaFree(d_B); cudaFree(d_C);
    free(h_A); free(h_B); free(h_C);
    cudaEventDestroy(start); cudaEventDestroy(stop);

    return 0;
}