# Content-Aware Image Resizing (Seam Carving): CPU vs. OpenMP vs. CUDA

A C++17 and CUDA implementation of **Seam Carving** for content-aware image resizing, featuring a back-to-back performance benchmark comparing three execution models:

1. **Sequential CPU** (Single-threaded C++ baseline)
2. **Multi-threaded CPU** (OpenMP with double-buffered parallel pixel removal)
3. **GPU Accelerated** (Custom CUDA kernels targeting NVIDIA Turing architecture)

---

## Overview & Algorithm

Unlike standard cropping or scaling, seam carving resizes an image by iteratively finding and removing connected paths of lowest-importance pixels (**seams**) from top to bottom, preserving foreground subjects while compressing low-detail backgrounds.

Each vertical seam removal consists of four phases:

1. **Dual-Gradient Energy Map:** Computes per-pixel visual importance across RGB channels using horizontal and vertical color differences:
   $$E(x, y) = \sum_{c=0}^{2} \left(I(x_R, y, c) - I(x_L, y, c)\right)^2 + \sum_{c=0}^{2} \left(I(x, y_D, c) - I(x, y_U, c)\right)^2$$
2. **Dynamic Programming (DP) Table:** Accumulates minimum seam costs row-by-row from top to bottom:
   $$DP(x, y) = E(x, y) + \min\bigl(DP(x-1, y-1),\; DP(x, y-1),\; DP(x+1, y-1)\bigr)$$
3. **Backtracking:** Locates the minimum cumulative cost in the bottom row and traces the optimal seam upward to row `0`.
4. **Seam Removal (Double Buffering):** Shifts pixels to close the removed seam without race conditions by writing to a secondary buffer and swapping pointers in $O(1)$ time.

---

## Implementation Details

* **CPU (`seamcarver.h`):** Uses direct row-pointer arithmetic and double-buffered `std::memcpy` row shifts. In the OpenMP pass, `#pragma omp parallel for schedule(static)` parallelizes both the energy map computation and seam removal across all available threads, while keeping the row-dependent DP pass sequential to avoid per-row thread-barrier overhead.
* **CUDA (`seamcarver_cuda.cu`):** Keeps the image resident in GPU VRAM for the entire carving loop (one `HostToDevice` transfer at the start, one `DeviceToHost` transfer at the end) using four custom kernels:
  * `compute_energy_kernel`: 2D grid (`16x16` thread blocks), one thread per pixel.
  * `build_dp_row_kernel`: 1D grid (`256` threads/block), launched sequentially per row.
  * `find_seam_kernel`: Single-thread GPU backtracking (`<<<1, 1>>>`) to avoid copying the DP table back to host RAM.
  * `remove_seam_kernel`: 2D grid double-buffered parallel pixel shift.
  * Includes a `CUDA_CHECK` error-handling macro and a `cuda_warmup()` (`cudaFree(0)`) call prior to timing to exclude one-time driver context initialization.

---

## Benchmark Results

All benchmarks were compiled in **Release** mode and timed using `std::chrono::high_resolution_clock` while removing **200 vertical seams** from the same input image.

**Test Environment:**
* **CPU:** Intel Core i9-9900K (8 cores / 16 threads)
* **GPU:** NVIDIA GeForce RTX 2080 (Turing, Compute Capability 7.5)
* **Toolchain:** MSVC (Visual Studio 2019, `amd64`), CUDA Toolkit 12.8, CMake 3.25+, OpenMP

| Image Resolution | Pixels | CPU Sequential (1 thread) | CPU OpenMP (16 threads) | CUDA GPU (RTX 2080) |
| :--- | :--- | :--- | :--- | :--- |
| **1920 × 1080** (Full HD) | 2.07 MP | `2094.64 ms` | `1271.49 ms` (`1.65x`) | `666.66 ms` (`3.14x`) |
| **3840 × 2160** (4K UHD) | 8.29 MP | `8582.48 ms` | `5094.09 ms` (`1.68x`) | `1325.45 ms` (`6.48x`) |

### Key Performance Takeaways

* **Amdahl's Law on CPU:** Parallelizing energy calculation and pixel removal delivers a consistent **1.65x–1.68x** speedup with OpenMP on the i9-9900K, while further scaling is bounded by the sequential DP table pass. Both CPU versions scale linearly ($4\times$) with total pixel count from 1080p to 4K.
* **Kernel-Launch Scaling on GPU:** Going from 1080p to 4K quadruples the pixel count ($4\times$), yet GPU runtime only doubled ($2\times$, from `666.66 ms` to `1325.45 ms`). Doubling the image width was absorbed almost for free by the RTX 2080's cores, while doubling the height doubled the number of `build_dp_row_kernel` launches (from `215,800` to `431,800`), demonstrating that row-by-row launch overhead is the primary GPU bottleneck.

---

## Project Structure

```text
├── CMakeLists.txt          # Multi-language (CXX + CUDA) build configuration
├── main.cpp                # Image I/O and 3-way std::chrono benchmark harness
├── seamcarver.h            # Sequential & OpenMP CPU seam carving engine
├── seamcarver_cuda.cu      # CUDA kernels, VRAM management, and warmup wrapper
├── stb_image.h             # Single-header image loader (stb)
└── stb_image_write.h       # Single-header PNG writer (stb)
