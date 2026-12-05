# Chapter 2 — Heterogeneous data parallel computing

These questions are paraphrased from the chapter exercises. The [matrix multiplication example](code/matrix_mul.cu) demonstrates one-dimensional thread indexing, allocation, transfers and a kernel launch; it is a separate example rather than a solution to these vector exercises.

## Exercises

### Exercise 1 — One element per thread

**Question:** How can a thread find its global index in a one-dimensional grid?

**Answer:** `i = blockIdx.x * blockDim.x + threadIdx.x`. The block offset and the thread's position within the block give each thread a distinct index.

### Exercise 2 — Two adjacent elements per thread

**Question:** How can each thread find the first of two consecutive elements assigned to it?

**Answer:** `i = 2 * (blockIdx.x * blockDim.x + threadIdx.x)`; the second index is `i + 1`. Check each index against the vector length.

### Exercise 3 — Two sections per block

**Question:** If each block handles two consecutive sections, each `blockDim.x` elements long, which two elements does each thread handle?

**Answer:** The first is `i = 2 * blockIdx.x * blockDim.x + threadIdx.x`; the second is `i + blockDim.x`. Check both against the vector length.

### Exercise 4 — Grid size

**Question:** How many threads are launched to cover 8,000 elements with 1,024 threads per block and one element per thread?

**Answer:** `ceil(8000 / 1024) = 8` blocks, or `8 × 1024 = 8,192` threads. A bounds check excludes 192 excess threads.

### Exercise 5 — Allocation size

**Question:** How many bytes should be requested for `v` integers on the device?

**Answer:** `v * sizeof(int)` bytes.

### Exercise 6 — Allocation pointer

**Question:** What pointer argument lets `cudaMalloc` assign device memory to `float *A_d`?

**Answer:** Pass `&A_d` to the C++ CUDA overload, for example `cudaMalloc(&A_d, n * sizeof(float))`. The C-style form uses `(void **)&A_d`.

### Exercise 7 — Host-to-device copy

**Question:** How do you copy 3,000 bytes from host pointer `A_h` to device pointer `A_d`?

**Answer:** `cudaMemcpy(A_d, A_h, 3000, cudaMemcpyHostToDevice)`. The destination comes first.

### Exercise 8 — Error type

**Question:** What type holds a CUDA runtime API error result?

**Answer:** `cudaError_t`; compare the result with `cudaSuccess`.

### Exercise 9 — Launch and bounds check

**Question:** For `N = 200000`, a block size of 128 and a rounded-up grid, how many blocks and threads are launched, and how many threads pass `i < N`?

**Answer:** There are `ceil(200000 / 128) = 1,563` blocks and `1,563 × 128 = 200,064` launched threads. All evaluate the index and bounds condition; 200,000 pass the condition and 64 do not.

### Exercise 10 — Host and device functions

**Question:** How can a function be made callable from both CPU and GPU code without writing it twice?

**Answer:** Mark a suitable function `__host__ __device__` so the compiler produces host and device versions. Its implementation must be compatible with both execution environments.
