# Module 3 — GEMM

## Experiment: SGEMM optimization ladder

**Hardware**: NVIDIA GeForce RTX 4070 Ti (Ada Lovelace, 12 GB)
**CUDA**: 12.4 | **Matrix**: 4096×4096 float32
**Peak compute**: 39.9 TFLOP/s | **Peak BW**: ~340 GB/s (measured)
**Roofline knee**: ~117 FLOP/byte | **GEMM arith. intensity**: 683 FLOP/byte

### Results

| Kernel | TFLOP/s | % of cuBLAS | Speedup vs prev |
|---|---|---|---|
| K1 naive | ~2.0 | 7% | — |
| K2 smem tiling | ~2.7 | 10% | 1.4× |
| K3 register tiling | ~14.7 | 54% | 5.6× |
| K4 vec4 (float4 loads) | ~11.1 | 41% | 0.78× |
| cuBLAS SGEMM | ~27.0 | 100% | — |

Raw results: `results/k1_naive.txt`, `k2_smem.txt`, `k3_reg_tile.txt`, `k4_vec4_fixed.txt`

### Kernels

**K1 naive**: one thread per output element, full K loop from global memory.
Arithmetic intensity ~0.25 FLOP/byte — deeply memory-bound despite GEMM
being a compute-bound operation in theory. L2 cache partially masks the
penalty (actual result ~2 TFLOP/s vs theoretical ~0.085 TFLOP/s ceiling).

**K2 smem tiling**: 32×32 tile staged through shared memory. Global memory
traffic reduced by 32×. However, block size 32×32 = 1024 threads limits
occupancy to 1 block/SM on Ada Lovelace (1536 thread limit). Single
accumulator register means ILP=1 — the serial dependency chain stalls the
FMA pipeline. Result: only 1.4× over K1 despite 32× traffic reduction.

**K3 register tiling**: each thread computes an 8×8 output sub-block, keeping
64 independent accumulator registers live. Block reduced to 16×16 = 256
threads → 6 blocks/SM. ILP jumps from 1 to 64 — the compiler can freely
reorder 64 independent FMA chains to keep the pipeline full. This is the
single biggest architectural change: 5.6× speedup, reaching 54% of cuBLAS.

**K4 vec4**: float4 vectorized global→SMEM loads. First attempt stored the
float4 as 4 scalar writes into float SMEM, introducing a 4-way bank conflict
that fully cancelled the load benefit (0.75× vs K3). Fixed version stores
float4 directly into float4-typed SMEM (single 128-bit instruction, no bank
conflict). Despite the correct implementation, K4 is still 22% slower than
K3. Root cause: K3 is already compute-bound. Optimizing the load path of a
compute-bound kernel has zero theoretical benefit, and any compiler/scheduling
side-effects produce net regression. float4 loads are valuable in
memory-bound kernels (e.g. elementwise ops, transpose) but counterproductive
here.

### Conclusions

1. **Theoretical arithmetic intensity ≠ actual behavior at small scale.**
   K1's AI is 0.25 FLOP/byte (memory-bound), but the 48 MB L2 absorbs much
   of the repeated access, yielding ~2 TFLOP/s instead of the theoretical
   0.085 TFLOP/s ceiling. The roofline model is a bound, not a prediction.

2. **SMEM tiling alone is insufficient without ILP.**
   K2 reduces global memory traffic by 32× but gains only 1.4×. The bottleneck
   shifted from memory bandwidth to instruction-level serialization. Fixing
   memory without fixing compute parallelism leaves most of the gain on the
   table.

3. **Register tiling is the dominant optimization for GEMM.**
   K2→K3 (5.6×) dwarfs K1→K2 (1.4×). Giving each thread more independent
   work — and therefore more independent registers — is what fills the FMA
   pipeline. This is the same principle behind cuBLAS and every high-
   performance GEMM implementation.

4. **float4 must be applied end-to-end or not at all.**
   float4 global load + scalar SMEM store = bank conflict = net regression.
   The vectorization must cover the full path: global load → register →
   SMEM store, using float4-typed SMEM for the store.

5. **float4 has no benefit for compute-bound kernels.**
   Once a kernel is compute-bound (K3 at 14.7 TFLOP/s >> memory ceiling),
   optimizing the load path cannot improve throughput. The remaining 1.8×
   gap to cuBLAS comes from double buffering (load/compute overlap) and
   assembly-level instruction scheduling — not from load vectorization.

6. **The gap to cuBLAS is well-understood.**
   cuBLAS closes the remaining 1.8× through: (a) double buffering to overlap
   tile loads with computation, (b) larger BK to amortize SMEM access across
   more FMAs, (c) hand-written PTX/SASS for precise instruction scheduling.
   These techniques are architecturally correct extensions of K3 — not magic.

### Key mental model

GEMM optimization is a three-layer problem:
- **Layer 1 (K1→K2)**: reduce global memory traffic via SMEM tiling
- **Layer 2 (K2→K3)**: increase instruction-level parallelism via register tiling
- **Layer 3 (K3→cuBLAS)**: overlap load and compute via double buffering

Each layer assumes the previous one is solved. Applying layer 3 techniques
(float4) without layer 2 (register tiling) produces little benefit.