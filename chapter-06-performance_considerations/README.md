# Chapter 6 — Performance considerations

## Exercises

### Exercise 1 — Corner turning in tiled matrix multiplication

**Question:** Write the tiled matrix-multiplication kernel that follows the corner-turning design in Figure 6.4.

**Answer:** `M` is loaded row-wise as usual. For `N`, each block cooperatively reads the elements that form a column of the logical matrix as contiguous rows of a transposed memory layout. Shared memory changes that layout back for the multiply, so both global loads are coalesced.

```cpp
__global__ void tiledMatrixMulCornerTurned(const float* M, const float* N,
                                            float* P, int m, int n, int o) {
    __shared__ float Mds[TILE_WIDTH][TILE_WIDTH];
    __shared__ float Nds[TILE_WIDTH][TILE_WIDTH];

    const int row = blockIdx.y * TILE_WIDTH + threadIdx.y;
    const int col = blockIdx.x * TILE_WIDTH + threadIdx.x;
    float sum = 0.0f;

    for (int phase = 0; phase < (n + TILE_WIDTH - 1) / TILE_WIDTH; ++phase) {
        const int kForM = phase * TILE_WIDTH + threadIdx.x;
        const int kForN = phase * TILE_WIDTH + threadIdx.y;

        Mds[threadIdx.y][threadIdx.x] =
            (row < m && kForM < n) ? M[row * n + kForM] : 0.0f;
        // N is stored in the corner-turned layout: N[col][k].
        Nds[threadIdx.y][threadIdx.x] =
            (col < o && kForN < n) ? N[col * n + kForN] : 0.0f;

        __syncthreads();
        for (int k = 0; k < TILE_WIDTH; ++k)
            sum += Mds[threadIdx.y][k] * Nds[k][threadIdx.x];
        __syncthreads();
    }

    if (row < m && col < o)
        P[row * o + col] = sum;
}
```

The bounds checks allow partially filled edge tiles. As in the figure, the layout of `N` must match the `N[col * n + kForN]` indexing.

### Exercise 2 — Block widths and coalescing

**Question:** For square tiled blocks, which `BLOCK_SIZE` values completely avoid uncoalesced global-memory accesses?

**Answer:** The block width should be a multiple of the warp size (32). Then the lanes of a warp remain in one row of the tile and access adjacent `float` locations. A width below 32 lets a warp cross row boundaries, which breaks this access pattern. In practice, resource limits make very large widths unattractive, so 32 is the usual choice.

### Exercise 3 — Access patterns in `foo_kernel`

**Question:** Classify each marked access in the kernel as coalesced, uncoalesced, or not applicable.

**Answer:** Coalescing concerns global-memory accesses; it does not apply to the shared-memory arrays.

| Access | Classification | Reason |
| --- | --- | --- |
| `a[i]` (line 05) | Coalesced | Adjacent threads read consecutive elements. |
| `a_s[threadIdx.x]` (line 05) | Not applicable | `a_s` is shared memory. |
| `b[j * blockDim.x * gridDim.x + i]` (line 07) | Coalesced | Only `i` varies across neighboring threads. |
| `c[i * 4 + j]` (line 07) | Uncoalesced | Neighboring threads are separated by four `float` elements. |
| `bc_s[j * 256 + threadIdx.x]` (line 07) | Not applicable | `bc_s` is shared memory. |
| `a_s[threadIdx.x]` (line 10) | Not applicable | `a_s` is shared memory. |
| `d[i + 8]` (line 10) | Coalesced | The constant offset does not change the unit stride. |
| `bc_s[threadIdx.x * 4]` (line 11) | Not applicable | `bc_s` is shared memory. |
| `e[i * 8]` (line 11) | Uncoalesced | Adjacent threads access locations eight elements apart. |

### Exercise 4 — Operation intensity of matrix multiplication

**Question:** Find the floating-point-operation-to-global-memory-traffic ratio for the following `float` matrix-multiplication kernels.

**Answer:** Count roughly `2n` floating-point operations per output element: `n` multiplies and about `n` adds. Each `float` transfer is four bytes.

- **a. Untiled kernel:** Two length-`n` input rows are fetched for each output, or `2n` loads. The intensity is `2n / (2n × 4) = 0.25` OP/B.
- **b. 32 × 32 tiling:** Each thread causes `n / 32` global loads from each input matrix after cooperative tile reuse. The intensity is `2n / (2n / 32 × 4) = 8` OP/B, a 32× improvement over the untiled case.
- **c. 32 × 32 tiling with coarsening factor 4:** The `M` tile is reused across four output tiles, reducing its load contribution to `n / 128`; `N` still contributes `n / 32`. Thus the intensity is `2n / ((n / 128 + n / 32) × 4) = 12.8` OP/B.

These are algorithmic request counts. Caches, stores, and hardware-level transaction behavior can change measured traffic.
