# Module 2 — Memory Access Patterns

## Experiment: Matrix Transpose

**Hardware**: NVIDIA GeForce RTX 4070 Ti (Ada Lovelace, 12 GB)  
**CUDA**: 12.4 | **Matrix**: 4096×4096 float32 (134 MB)  
**Theoretical peak BW**: 504 GB/s | **Measured copy ceiling**: ~340 GB/s (67% of peak)

### Results (averaged over 3 runs)

| Kernel | Bandwidth | vs ceiling |
|---|---|---|
| copy (ceiling) | ~340 GB/s | 100% |
| naive | ~181 GB/s | ~53% |
| smem (with conflicts) | ~341 GB/s | ~100% |
| no_conflict (padded) | ~341 GB/s | ~100% |

Raw results: `results/transpose_bandwidth.txt`

### Kernels

- **copy**: coalesced read + coalesced write. Establishes the bandwidth ceiling.
- **naive**: coalesced read, scattered write. Each warp's 32 writes hit 32 different
  128-byte cache lines, using only 4 of 128 bytes each (~3% sector utilization on writes).
- **smem**: tiles through shared memory. Global reads and writes both coalesced.
  32-way bank conflict on the shared memory column read, but partially hidden by hardware.
- **no_conflict**: identical to smem but tile padded to 33 columns.
  Column elements map to banks 0,1,2,...,31 — all distinct, zero conflicts.

### Conclusions

1. **Naive transpose costs ~47% bandwidth** due to scattered writes.
   A warp writing one column of the output touches 32 separate cache lines
   and wastes ~97% of the data fetched. This is the worst-case coalescing failure.

2. **Shared memory staging recovers nearly all lost bandwidth.**
   Loading a tile into SMEM with a coalesced read, then writing it back
   to global memory with a coalesced write, brings bandwidth from ~53%
   to ~96–99% of the copy ceiling. The SMEM indirection costs nothing
   compared to the global memory traffic it saves.

3. **Bank conflict padding is architecturally correct but measurably invisible
   on Ada Lovelace** at this matrix size. The smem and no_conflict kernels
   produce nearly identical bandwidth (±10%) across runs, with run-to-run
   variance exceeding the padding benefit. Ada's 48 MB L2 and improved
   shared memory crossbar absorb the serialization penalty that would be
   clearly visible on Pascal or Volta.

4. **Effective bandwidth ceiling is ~67% of theoretical.**
   The 504 GB/s spec assumes perfect DRAM utilization. Real kernels
   see ~340 GB/s due to DRAM row precharge cycles, ECC overhead,
   and TLB/address-translation costs. This is the true roofline ceiling
   for any memory-bound kernel on this GPU.

5. **Profiling in WSL2 requires Windows-side registry changes.**
   `ncu` hardware counter access (ERR_NVGPUCTRPERM) is blocked by the
   WSL2 kernel driver by default regardless of sudo. Fix:
   `HKLM\SYSTEM\...\nvlddmkm → RmProfilingAdminOnly = 0` + full reboot.

### Key mental model

The GPU fetches memory in 128-byte cache line units. A warp of 32 threads
reading/writing consecutive 4-byte floats fits in one cache line (coalesced).
The same warp accessing a column of a row-major matrix touches 32 separate
cache lines — 32× the traffic for the same amount of data. Shared memory
breaks this coupling: load a tile with row-wise (coalesced) accesses,
transpose inside SMEM, write back with row-wise (coalesced) accesses.