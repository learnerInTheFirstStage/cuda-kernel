// common/cuda_helpers.cuh
// Shared CUDA utilities for all cuda_learn modules.
// Include this header instead of defining CUDA_CHECK in each .cu file.
//
// Usage:
//   #include "../common/cuda_helpers.cuh"

#pragma once

#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <cublas_v2.h>

// ---------------------------------------------------------------------------
// CUDA_CHECK — abort on any CUDA runtime error with file/line context.
// Wrap every CUDA API call: CUDA_CHECK(cudaMalloc(...));
// ---------------------------------------------------------------------------
#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t _e = (call);                                               \
        if (_e != cudaSuccess) {                                               \
            fprintf(stderr, "CUDA error %s:%d  %s\n",                         \
                    __FILE__, __LINE__, cudaGetErrorString(_e));               \
            std::exit(EXIT_FAILURE);                                           \
        }                                                                      \
    } while (0)

// ---------------------------------------------------------------------------
// CUBLAS_CHECK — abort on any cuBLAS error with file/line context.
// Wrap every cuBLAS API call: CUBLAS_CHECK(cublasSgemm(...));
// ---------------------------------------------------------------------------
#define CUBLAS_CHECK(call)                                                     \
    do {                                                                       \
        cublasStatus_t _s = (call);                                            \
        if (_s != CUBLAS_STATUS_SUCCESS) {                                     \
            fprintf(stderr, "cuBLAS error %s:%d  status=%d\n",                \
                    __FILE__, __LINE__, (int)_s);                              \
            std::exit(EXIT_FAILURE);                                           \
        }                                                                      \
    } while (0)

// ---------------------------------------------------------------------------
// print_device_info — one-liner summary printed at the top of each experiment.
// ---------------------------------------------------------------------------
inline void print_device_info(int device = 0)
{
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
    printf("Device : %s\n", prop.name);
    printf("SMs    : %d  |  Shared mem/SM : %zu KB  |  L2 : %d MB\n",
           prop.multiProcessorCount,
           prop.sharedMemPerMultiprocessor / 1024,
           prop.l2CacheSize / (1024 * 1024));
    printf("Peak BW: %.0f GB/s\n\n",
           2.0f * prop.memoryClockRate * 1e3f
           * (prop.memoryBusWidth / 8) / 1e9f);
}

// ---------------------------------------------------------------------------
// gpu_peak_bandwidth_GBs — returns theoretical peak memory bandwidth.
// ---------------------------------------------------------------------------
inline float gpu_peak_bandwidth_GBs(int device = 0)
{
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
    return 2.0f * prop.memoryClockRate * 1e3f
           * (prop.memoryBusWidth / 8) / 1e9f;
}
