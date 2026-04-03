# Module 1 — GPU Execution Model & Vector Addition

## What this module covers
- CUDA thread hierarchy: thread / block / warp / grid
- How to write, compile, and benchmark a basic kernel
- Understanding memory-bound kernels via the roofline model

## Hardware
- GPU: NVIDIA GeForce RTX 4070 Ti (Ada Lovelace)
- Theoretical peak memory bandwidth: 504 GB/s
- CUDA version: 12.4

## Experiment 1: block size sweep on vector addition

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

## Experiment 2: warp divergence

Warp divergence occurs when threads within the same warp (32 threads)
take different code paths. The warp scheduler must serialize all active
branches, masking idle threads — reducing effective throughput.

### Setup

Each branch performs 2000 iterations of multiply-add to ensure the kernel
is compute-bound. Without sufficient compute intensity, memory latency
hides the divergence penalty entirely (validated in early iterations of
this experiment).

### Experiment 2.1 — structural divergence (branch on thread index)

| kernel | time (ms) | slowdown |
|--------|-----------|----------|
| k_no_divergence (warp-uniform) | 0.501 | 1.00x |
| k_full_divergence (50/50 split) | 0.920 | 1.84x |

Theoretical maximum for a 50/50 split: 2.00x.
Observed 1.84x — slightly below theoretical due to warp scheduler
partially overlapping branch execution across warps.

### Experiment 2.2 — data-dependent divergence (same kernel, different inputs)

| kernel | input layout | time (ms) | slowdown |
|--------|-------------|-----------|----------|
| k_data_divergence | blocky (warp-uniform) | 0.498 | 1.00x |
| k_data_divergence | interleaved (16/16 split) | 0.941 | 1.89x |

**Same kernel, same binary — only the data layout changes.**
Blocky input: all 32 threads in a warp see identical values → one branch.
Interleaved input: even/odd lanes see different values → warp splits 16/16.

### Key lessons

1. Divergence only costs when it happens *within* a warp. Different warps
   taking different branches is free.
2. A kernel must be compute-bound for divergence to be measurable.
   Memory latency hides the penalty below ~16 iterations per branch.
3. **Divergence is a data problem, not just a code problem.** The same
   kernel can run at 1x or ~2x slower depending on input layout.
4. In practice: transformer attention with padding masks causes exactly
   this pattern — masked tokens force per-token branching within warps.

### Benchmark design lessons

Three failure modes encountered during this experiment:
- Compiler optimized away the branches entirely (v1) — always check PTX
- Kernel remained memory-bound despite added compute (v2) — use roofline
- Input data semantics coupled with branch threshold (v3) — isolate variables