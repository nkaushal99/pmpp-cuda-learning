# Chapter 4 — Compute architecture and scheduling

## Exercises

### Exercise 1 — Warps, divergence, and SIMD efficiency

**Question:** A kernel is launched with `N = 1024` and 128 threads per block.

```cpp
__global__ void fooKernel(int *a, int *b) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (threadIdx.x < 40 || threadIdx.x >= 104) b[i] = a[i] + 1;
    if (i % 2 == 0) a[i] = b[i] * 2;
    for (unsigned int j = 0; j < 5 - (i % 3); ++j) b[i] += j;
}
```

**Warp counts.** A block contains `128 / 32 = 4` warps. The launch uses `ceil(1024 / 128) = 8` blocks, so the grid contains `8 × 4 = 32` warps.

**First conditional.** In every block, warp 0 (threads 0–31) is fully active; warp 1 (32–63) has only threads 32–39 active; warp 2 (64–95) is inactive; and warp 3 (96–127) has only threads 104–127 active. Therefore, 3 warps per block, or 24 grid warps, execute the statement. Warps 1 and 3 diverge, giving 16 divergent warps in the grid. Their SIMD efficiencies in block 0 are:

- Warp 0: `32 / 32 = 100%`
- Warp 1: `8 / 32 = 25%`
- Warp 3: `24 / 32 = 75%`

**Second conditional.** Every warp has 16 even-indexed threads, so all 32 warps execute the statement and all 32 diverge. Warp 0's SIMD efficiency is `16 / 32 = 50%`.

**Loop.** Since `i % 3` can be 0, 1, or 2, each thread runs the loop 5, 4, or 3 times. The first three loop iterations have no divergence because every thread executes them. Iterations four and five diverge.

### Exercise 2 — Grid size for vector addition

**Question:** A vector of 2,000 elements is added with one output per thread and blocks of 512 threads. How many threads are launched?

**Answer:** Four blocks are needed: `ceil(2000 / 512) = 4`. The grid launches `4 × 512 = 2,048` threads, and the bounds check excludes the final 48 threads.

### Exercise 3 — Boundary-check divergence

**Question:** For Exercise 2, how many warps diverge because of the vector-length check?

**Answer:** The grid has `2,048 / 32 = 64` warps. Only the warp containing thread indices 1,984–2,015 is divergent: its first 16 threads process elements and its last 16 do not. The final warp (2,016–2,047) is fully inactive, not divergent.

### Exercise 4 — Barrier waiting time

**Question:** Eight threads reach a barrier after 2.0, 2.3, 3.0, 2.8, 2.4, 1.9, 2.6, and 2.9 microseconds. What percentage of their total time is spent waiting?

**Answer:** The slowest thread arrives after 3.0 microseconds. The aggregate waiting time is:

`(3.0 - 2.0) + (3.0 - 2.3) + (3.0 - 3.0) + (3.0 - 2.8) + (3.0 - 2.4) + (3.0 - 1.9) + (3.0 - 2.6) + (3.0 - 2.9) = 4.1 µs`.

All eight threads occupy `8 × 3.0 = 24.0 µs` up to the barrier, so the waiting fraction is `4.1 / 24.0 ≈ 17.1%`.

### Exercise 5 — Synchronization within one warp

**Question:** Can a kernel with 32 threads per block omit `__syncthreads()` wherever a barrier is needed?

**Answer:** No. A one-warp block does not automatically make every communication pattern safe. Modern GPUs can independently schedule threads within a warp, and memory operations may need an explicit synchronization point before their results are consumed. Use `__syncthreads()` for synchronization across the whole block; if the operation is intentionally limited to one warp, use the appropriate warp-level primitive such as `__syncwarp()` with the correct mask.

### Exercise 6 — Maximizing resident threads

**Question:** An SM supports at most 1,536 threads and four blocks. Which block size gives the most resident threads: 128, 256, 512, or 1,024?

**Answer:**

- 128 threads: `min(4, floor(1536 / 128)) × 128 = 512` threads
- 256 threads: `min(4, floor(1536 / 256)) × 256 = 1,024` threads
- 512 threads: `min(4, floor(1536 / 512)) × 512 = 1,536` threads
- 1,024 threads: `min(4, floor(1536 / 1024)) × 1024 = 1,024` threads

The 512-thread block configuration is the best of these choices.

### Exercise 7 — Feasibility and occupancy

**Question:** A device permits 64 blocks and 2,048 threads per SM. Which assignments are possible, and what is each occupancy?

| Assignment | Threads per SM | Possible? | Occupancy |
| --- | ---: | --- | ---: |
| 8 blocks × 128 threads | 1,024 | Yes | 50% |
| 16 blocks × 64 threads | 1,024 | Yes | 50% |
| 32 blocks × 32 threads | 1,024 | Yes | 50% |
| 64 blocks × 32 threads | 2,048 | Yes | 100% |
| 32 blocks × 64 threads | 2,048 | Yes | 100% |

### Exercise 8 — Occupancy limits from blocks and registers

**Question:** A GPU provides 2,048 threads, 32 blocks, and 65,536 registers per SM. Can each kernel reach full occupancy?

- **128 threads per block, 30 registers per thread:** Each block needs `128 × 30 = 3,840` registers. Sixteen blocks provide 2,048 threads and use 61,440 registers, so full occupancy is possible.
- **32 threads per block, 29 registers per thread:** The 32-block limit allows only `32 × 32 = 1,024` threads. Occupancy is 50%; the block-count limit prevents full occupancy.
- **256 threads per block, 34 registers per thread:** Each block needs `256 × 34 = 8,704` registers. Seven blocks fit in the register budget, for `7 × 256 = 1,792` threads and `1,792 / 2,048 = 87.5%` occupancy. Registers are the limiting resource.

### Exercise 9 — Validity of a matrix-multiplication launch

**Question:** A student claims to multiply two `1024 × 1024` matrices with `32 × 32` thread blocks on a device limited to 512 threads per block, with one thread calculating each output element. Is the claim plausible?

**Answer:** No. A `32 × 32` block contains 1,024 threads, which exceeds the device's 512-thread block limit, so this kernel launch is invalid. The stated limit of eight resident blocks per SM does not change that constraint.
