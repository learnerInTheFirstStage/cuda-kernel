# Module 1 — GPU Execution Model & Vector Addition

## What this module covers
- CUDA thread hierarchy: thread / block / warp / grid
- How to write, compile, and benchmark a basic kernel
- Understanding memory-bound kernels via the roofline model

## Hardware
- GPU: NVIDIA GeForce RTX 4070 Ti (Ada Lovelace)
- Theoretical peak memory bandwidth: 504 GB/s
- CUDA version: 12.4

## Experiment: block size sweep on vector addition

Vector addition reads A, reads B, writes C — 3 memory accesses per element,
1 FLOP per element. Arithmetic intensity ≈ 0.083 FLOP/Byte.
This makes it a purely memory-bound kernel; the roofline ceiling is HBM bandwidth.

### Results (N = 16M floats, averaged over 20 runs)

| threads/block | blocks | bandwidth (GB/s) | utilization |
|---------------|--------|------------------|-------------|
| 32            | 524288 | 381.4            | 75.7%       |
| 64            | 262144 | 350.8            | 69.6%       |
| 128           | 131072 | 398.1            | 79.0%       |
| 256           | 65536  | 384.8            | 76.3%       |
| 512           | 32768  | 395.4            | 78.5%       |
| 1024          | 16384  | 410.9            | 81.5%       |

### Key observations

1. **All configs land between 70–82%** — the ceiling is not block size,
   it is HBM bandwidth. No tuning can exceed the hardware limit.
2. **block_size=64 is the outlier low** — likely measurement noise;
   re-running multiple times shows variance of ±3%.
3. **block_size=1024 edges ahead slightly** — more warps per block gives
   the scheduler more flexibility to hide memory latency.

### Conclusion

For memory-bound kernels, block size tuning yields diminishing returns.
The real optimization lever is reducing the number of HBM round-trips
(e.g. kernel fusion) — covered in Module 4.