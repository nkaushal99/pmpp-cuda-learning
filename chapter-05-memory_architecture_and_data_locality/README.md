# Chapter 5 — Memory architecture and data locality

## Exercises

### Exercise 1 — Shared memory for matrix addition

**Question:** Can shared memory reduce global memory bandwidth for elementwise matrix addition?

**Answer:** Each input element is used for only one output element. Since threads do not reuse one another's inputs, staging them in shared memory does not reduce the required global reads or output writes.

### Exercise 2 — Comparing tile sizes

**Question:** Compare `2 × 2` and `4 × 4` tiles for multiplying two `8 × 8` matrices. How does tiling affect input traffic?

**Answer:** Without tiling, computing 64 output elements requires `64 × 8 × 2 = 1,024` input loads. With square tiles of width `T`, each block loads two `T × T` tiles in each of `8 / T` phases, and there are `(8 / T)²` output blocks.

| Tile | Blocks | Phases per block | Input loads | Reduction |
| --- | ---: | ---: | ---: | ---: |
| `2 × 2` | 16 | 4 | 512 | 2× |
| `4 × 4` | 4 | 2 | 256 | 4× |

These counts assume full tiles and count requested input loads, without accounting for caches. Output writes are unchanged.

### Exercise 3 — Barriers in tiled multiplication

**Question:** What happens if either barrier in the tiled matrix multiplication kernel is omitted?

**Answer:** Without the barrier after loading a tile, a thread can read shared memory before another thread has filled it. Without the barrier after the computation, a thread can overwrite a tile for the next phase while another thread is still using it. Omitting both permits both races.

### Exercise 4 — Sharing values between threads

**Question:** Assuming sufficient capacity, why use shared memory instead of registers for values fetched from global memory?

**Answer:** Shared memory can be accessed by all threads in a block, allowing a value to be loaded once and reused by multiple threads. A register belongs to one thread; sharing its value requires an additional communication mechanism.

### Exercise 5 — A `32 × 32` tile

**Question:** How much does a `32 × 32` tile reduce input traffic in tiled matrix multiplication?

**Answer:** For full tiles, each loaded input value can be used by 32 threads in its block. This reduces requested global input loads by a factor of 32 relative to the basic one-thread-per-output kernel, ignoring caches and boundary effects. Output traffic is not reduced.

### Exercise 6 — Local variables

**Question:** A kernel launches 1,000 blocks of 512 threads. How many instances of a kernel-local variable exist over the launch?

**Answer:** Each thread has its own instance, for `1,000 × 512 = 512,000` instances. They need not all exist simultaneously, and the compiler may keep a variable in a register or optimize it away.

### Exercise 7 — Shared variables

**Question:** How many instances are there if the variable is declared in shared memory instead?

**Answer:** There is one instance per block, or 1,000 instances over the launch. Only resident blocks need their instances at a given time.

### Exercise 8 — Input loads with and without tiling

**Question:** For two `N × N` matrices, how often is each input element requested from global memory with no tiling and with `T × T` tiles?

**Answer:** In the basic kernel, each input element is requested `N` times. With full `T × T` tiles, it is requested `N / T` times, because a block reuses each loaded element for `T` output computations. For dimensions not divisible by `T`, boundary blocks require separate consideration. These are request counts, not necessarily physical memory transactions.

### Exercise 9 — Compute or memory bound

**Question:** A kernel performs 36 floating-point operations and seven 32-bit global memory accesses per thread. Classify it on devices with (a) 200 GFLOP/s and 100 GB/s, and (b) 300 GFLOP/s and 250 GB/s.

**Answer:** Its arithmetic intensity is `36 / (7 × 4) ≈ 1.286` operations per byte. Comparing ideal peak limits:

- **a:** Memory bandwidth permits about `100 × 1.286 = 128.6` GFLOP/s, below the 200 GFLOP/s compute peak: memory-bound.
- **b:** Memory bandwidth permits about `250 × 1.286 = 321.4` GFLOP/s, above the 300 GFLOP/s compute peak: compute-bound.

This is a peak-based estimate; actual performance depends on attainable bandwidth, instruction throughput, and access patterns.

### Exercise 10 — Transposing tiles

**Question:** A kernel loads a square tile into shared memory and writes it back transposed, with tile widths from 1 to 20. What synchronization is needed?

**Answer:** Width 1 needs no inter-thread communication. For larger widths, a thread can read an element before its partner has written it, so correct execution is not guaranteed without a block barrier. Insert `__syncthreads()` between the load and the transposed read. Using `BLOCK_WIDTH` consistently for the block offset also avoids the reference example's inconsistent `BLOCK_SIZE` name:

```cpp
__global__ void blockTranspose(float *a, int width) {
    __shared__ float tile[BLOCK_WIDTH][BLOCK_WIDTH];
    int x = blockIdx.x * BLOCK_WIDTH + threadIdx.x;
    int y = blockIdx.y * BLOCK_WIDTH + threadIdx.y;
    int index = y * width + x;
    tile[threadIdx.y][threadIdx.x] = a[index];
    __syncthreads();
    a[index] = tile[threadIdx.x][threadIdx.y];
}
```

The exercise assumes both matrix dimensions are multiples of the tile width and a compatible launch configuration.

### Exercise 11 — Variable instances and operation intensity

**Question:** A kernel uses 1,024 threads in blocks of 128. Each thread has local `i` and `x[4]`; each block has shared `float y_s` and `float b_s[128]`. Each thread loads four floats from `a`, loads one from `b`, then evaluates the expression below and writes one float to `b`.

```cpp
b[i] = 2.5f*x[0] + 3.7f*x[1] + 6.3f*x[2] + 8.5f*x[3]
       + y_s*b_s[threadIdx.x] + b_s[(threadIdx.x + 3)%128];
```

**Answer:** There are 1,024 instances each of `i` and `x`, and eight instances each of `y_s` and `b_s`. The declared shared memory per block is `(1 + 128) × 4 = 516` bytes.

Counting five multiplications and five additions gives 10 floating-point operations per thread. Four input loads from `a`, one from `b`, and one output store total 24 bytes, giving `10 / 24 ≈ 0.417` operations per byte. This counts an FMA as two operations and includes the output store; actual compiled instructions and memory traffic may differ.

### Exercise 12 — Occupancy and shared memory

**Question:** An SM permits 2,048 threads, 32 blocks, 65,536 registers, and 96 KB shared memory. Can kernels using (a) 64 threads/block, 27 registers/thread and 4 KB shared memory, or (b) 256 threads/block, 31 registers/thread and 8 KB shared memory reach full occupancy?

**Answer:** Treating the stated shared-memory usage as **per block**, as the reference solution assumes:

- **a:** Shared memory permits `96 / 4 = 24` blocks, or 1,536 threads. Occupancy is 75%, limited by shared memory; registers and block count permit this configuration.
- **b:** Eight blocks provide 2,048 threads, using 63,488 registers and 64 KB shared memory. Full occupancy is possible under the stated limits.

If the shared-memory figures instead mean totals per SM, the first calculation does not apply. Actual hardware allocation granularity and other limits can also affect occupancy.
