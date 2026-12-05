# Chapter 3 — Multidimensional grids and data

## Exercises

### Exercise 1 — Matrix multiplication by row and column

**Question:** Implement matrix multiplication using two thread assignments: one thread per output row and one thread per output column. Consider how the launch configuration relates to each assignment.

**Part A — One thread per row.** Each thread selects an output row and loops over its columns, computing a dot product for each element. See the [complete program](code/exercise_1/matrix_multiplication_row_and_col.cu).

```cpp
__global__ void matmulRowKernel(const float *A, const float *B, float *C, int M, int K, int N) {
    int row = blockIdx.x*blockDim.x + threadIdx.x;

    if (row < M) {
        for (int col=0; col<N; col++) {
            float sum = 0.f;
            for (int i=0; i<K; i++) {
                sum += A[row*K + i] * B[i*N + col];
            }
            C[row*N + col] = sum;
        }
    }
}
```

**Part B — One thread per column.** Each thread selects an output column and loops over its rows, computing a dot product for each element.

```cpp
__global__ void matmulColKernel(const float *A, const float *B, float *C, int M, int K, int N) {
    int col = blockIdx.x*blockDim.x + threadIdx.x;

    if (col < N) {
        for (int row=0; row<M; row++) {
            float sum = 0.f;
            for (int i=0; i<K; i++) {
                sum += A[row*K + i] * B[i*N + col];
            }
            C[row*N + col] = sum;
        }
    }
}
```

For an output matrix with `M` rows and `N` columns, the row-based kernel launches enough threads for `M` rows, while the column-based kernel launches enough threads for `N` columns.

The program initializes matrices on the host, copies them to the GPU, and checks both kernels against the expected value of `600` for every output element.

**Part C — Comparing the designs.** The two mappings differ in how neighboring threads access row-major matrices:

- **One thread per row:** At the same output column, adjacent threads write elements in different rows, separated by `N` elements. For an output width of 4, their indices are `0, 4, 8, ...`. Reads from `A` are likewise separated by the row stride, while threads at the same loop iteration read the same element of `B`. Strided accesses can require more memory transactions and waste bandwidth.
- **One thread per column:** At the same output row, adjacent threads write consecutive elements, such as `0, 1, 2, ...`. They also read consecutive elements of `B` at each inner-loop iteration. These accesses are coalesced into fewer memory transactions. Threads read the same element of `A` at that point, allowing hardware to service the shared address efficiently.

The exact number of transactions depends on alignment, hardware, and access patterns; contiguous accesses do not necessarily become a single transaction. The column mapping may benefit from coalescing, but its actual performance should be measured.

Both designs also expose limited parallelism: they assign only one thread per output row or column, rather than one per output element. For example, a `500 × 500` output uses 500 useful threads in either design. With a `10 × 10,000` output, the row mapping has only 10 useful threads, each processing 10,000 output elements. Whether that is enough to keep a GPU busy depends on the hardware and workload; each output element also requires a dot product.

### Exercise 2 — Matrix-vector multiplication

**Question:** Implement a CUDA kernel for multiplying a square matrix by a vector, assigning one thread to each output element.

Each thread selects a row, computes its dot product with the input vector, and writes one element of the output vector. The matrix is stored in row-major order. See the [complete program](code/exercise_2/matrix_multiplication_row_and_col.cu).

```cpp
__global__ void matvecmulKernel(float *output_matrix, const float *input_matrix, const float *input_vector, int M) {
    int row = blockIdx.x*blockDim.x + threadIdx.x;

    if (row < M) {
        float sum = 0.f;
        for (int i=0; i<M; i++) {
            sum += input_matrix[row*M + i] * input_vector[i];
        }
        output_matrix[row] = sum;
    }
}
```

The launch rounds up to enough blocks for `M` rows; the bounds check excludes extra threads. The current program uses a `512 × 512` matrix of ones and a vector of twos, then checks that every output is `1024`. The launch is currently in `main`, rather than a separate host wrapper.

### Exercise 3 — Two-dimensional launch

**Question:** A kernel processes a `150 × 300` matrix using `dim3 block(16, 32)` and a grid rounded up to cover it. How many threads and blocks are launched, and how many threads process an element?

**Answer:** Each block has `16 × 32 = 512` threads. The grid has `ceil(300/16) × ceil(150/32) = 19 × 5 = 95` blocks, for `95 × 512 = 48,640` launched threads. The bounds check allows `150 × 300 = 45,000` threads to process matrix elements; the remaining 3,640 are outside the matrix.

### Exercise 4 — Matrix indexing

**Question:** For a matrix with width 400 and height 500, what is the zero-based index of row 20, column 10 in row-major and column-major storage?

**Answer:** Row-major: `20 × 400 + 10 = 8,010`. Column-major: `10 × 500 + 20 = 5,020`.

### Exercise 5 — Tensor indexing

**Question:** A row-major 3D tensor has width 400, height 500 and depth 300. What is the zero-based index at `(x, y, z) = (10, 20, 5)`?

**Answer:** `z × height × width + y × width + x = 5 × 500 × 400 + 20 × 400 + 10 = 1,008,010`.
