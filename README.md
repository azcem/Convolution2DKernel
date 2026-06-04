# `conv.cu` — CUDA 2D Convolution Kernels

Four progressively optimized CUDA kernels for 2D convolution, implemented from scratch. Each version isolates a specific hardware feature to demonstrate its impact on memory traffic and throughput.

---

## Versions

### 1. Global Memory Baseline — `convolution_2D_basic_kernel`

```cuda
__global__ void convolution_2D_basic_kernel(float *N, float *F, float *P,
                                             int r, int height, int width)
```

Each thread computes one output element by iterating over all `(2r+1)²` filter weights and the corresponding input patch, loading everything directly from global memory. No data is reused across threads.

- Filter loaded from global memory on every thread, every call
- Input patch loaded redundantly by all neighboring threads
- Memory traffic scales as `O(H × W × (2r+1)²)`

---

### 2. Filter in Constant Memory — `convolution_2D_const_mem_kernel`

```cuda
__global__ void convolution_2D_const_mem_kernel(float *N, float *P,
                                                 int r, int height, int width)
__constant__ float F_c[2*FILTER_RADIUS+1][2*FILTER_RADIUS+1];
```

The filter is stored in constant memory and loaded once on the host via `cudaMemcpyToSymbol`. When all threads in a warp iterate over the same filter element simultaneously, the value is fetched once from the constant cache and broadcast to all 32 threads at no extra cost.

- Filter reads served from constant cache (~8KB, highly optimized for broadcast)
- Input reads still go to global memory
- Speedup proportional to filter size — a 5×5 filter eliminates 25 redundant global reads per thread per output element

---

### 3. Tiled with Explicit Halo Loading — `convolution_tiled_2D_const_mem_kernel`

```cuda
#define IN_TILE_DIM  32
#define FILTER_RADIUS 2
#define OUT_TILE_DIM (IN_TILE_DIM - 2*FILTER_RADIUS)   // 28

__global__ void convolution_tiled_2D_const_mem_kernel(float *N, float *P,
                                                       int height, int width)
```

Threads cooperatively load a `32×32` input tile into shared memory, which covers both the `28×28` output tile and the surrounding halo border of width `FILTER_RADIUS`. The offset is baked into the thread-to-data mapping:

```cuda
int col = blockIdx.x * OUT_TILE_DIM + threadIdx.x - FILTER_RADIUS;
int row = blockIdx.y * OUT_TILE_DIM + threadIdx.y - FILTER_RADIUS;
```

So every thread loads exactly one element (or `0.0f` if out of bounds), and the halo is populated as a natural side effect. Only the inner `OUT_TILE_DIM × OUT_TILE_DIM` threads write output:

```cuda
if (tileCol >= 0 && tileCol < OUT_TILE_DIM && tileRow >= 0 && tileRow < OUT_TILE_DIM) {
    // compute pValue from N_s only — no global fallback needed
    P[row*width + col] = pValue;
}
```

Since the full halo is in shared memory, the inner compute loop is branch-free and reads exclusively from `N_s`.

**Tradeoff:** `OUT_TILE_DIM < IN_TILE_DIM` means only `(28/32)² ≈ 76%` of threads per block produce output. The halo threads do real work (loading) but don't write results.

---

### 4. Tiled with Cache-Assisted Halo — `convolution_cached_tiled_2D_const_mem_kernel`

```cuda
#define TILE_DIM 32

__global__ void convolution_cached_tiled_2D_const_mem_kernel(float *N, float *P,
                                                              int height, int width)
```

Each block loads only its `TILE_DIM × TILE_DIM` output region into shared memory — no halo padding. Threads map 1:1 to output elements (`blockIdx.x * TILE_DIM + threadIdx.x`), so 100% of threads produce output. When the convolution loop needs a halo element (one that falls outside the shared tile), it falls back to a direct global memory read:

```cuda
if (/* index within shared tile */) {
    pValue += F_c[fRow][fCol] * N_s[threadIdx.y - r + fRow][threadIdx.x - r + fCol];
} else {
    // halo: read from global, likely served from L2
    pValue += F_c[fRow][fCol] * N[(row-r+fRow)*width + col-r+fCol];
}
```

Halo elements sit at the edges of adjacent blocks' input regions. Because those blocks load overlapping data, halo addresses are usually still hot in the L2 cache when this block needs them.

**vs. Version 3:**

| | Version 3 (explicit halo) | Version 4 (cache halo) |
|---|---|---|
| Shared memory per block | `IN_TILE_DIM²` = 4096B | `TILE_DIM²` = 4096B (same here) |
| Output threads per block | `OUT_TILE_DIM²` = 784 | `TILE_DIM²` = 1024 |
| Halo correctness | guaranteed | depends on L2 reuse |
| Inner loop branches | none | yes (shared vs global check) |

With `FILTER_RADIUS=2` and `TILE_DIM=32`, version 4 gets 30% more output threads per block at the cost of branch divergence in the halo region.

---

## Configuration

```cpp
#define FILTER_RADIUS  2                          // filter is (2r+1)×(2r+1) = 5×5
#define TILE_DIM       32                         // versions 1, 2, 4
#define IN_TILE_DIM    32                         // version 3 input tile
#define OUT_TILE_DIM   (IN_TILE_DIM - 2*FILTER_RADIUS)  // = 28

__constant__ float F_c[2*FILTER_RADIUS+1][2*FILTER_RADIUS+1];
```

**Launch config (versions 1, 2, 4):**
```cpp
dim3 bd(TILE_DIM, TILE_DIM);
dim3 gd((width  + TILE_DIM - 1) / TILE_DIM,
        (height + TILE_DIM - 1) / TILE_DIM);
```

**Launch config (version 3):**
```cpp
dim3 bd1(IN_TILE_DIM, IN_TILE_DIM);
dim3 gd1((width  + OUT_TILE_DIM - 1) / OUT_TILE_DIM,
         (height + OUT_TILE_DIM - 1) / OUT_TILE_DIM);
```

---

## Build & Run

```bash
nvcc -O3 -arch=sm_75 -o conv main.cu
./conv 4096 4096      # height width
./conv                # defaults to 16×16
```

All four kernels run in sequence and results are compared against the baseline. A mismatch prints the differing values and which version failed.

---

## File Structure

```
.
├── main.cu
├── convolution_2D_basic_kernel.cu
├── convolution_2D_const_mem_kernel.cu
├── convolution_tiled_2D_const_mem_kernel.cu
├── convolution_cached_tiled_2D_const_mem_kernel.cu
└── README.md
```

---

## Performance
<img width="615" height="131" alt="Screenshot 2026-06-04 at 5 10 01 PM" src="https://github.com/user-attachments/assets/73085134-04d7-463b-94b0-cccd63d362fa" />
We can see from Nsight profiling data that the fastest implementation is the 3rd version with tiled halo cells loaded into shared memory. With a speedup of 1.94x over the basic implementation.

## References

- [Programming Massively Parallel Processors](https://www.elsevier.com/books/programming-massively-parallel-processors/kirk/978-0-12-811986-0) — Hwu, Kirk, Hajj — Ch. 7–8
- [CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/) — Constant Memory, Shared Memory
