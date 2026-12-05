//
// Created by Christos on 12/5/2026.
//
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdlib>
#include <iostream>

// Catches silent CUDA API and kernel launch errors
#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err = (call);                                              \
        if (err != cudaSuccess) {                                              \
            std::cerr << "CUDA Error at " << __FILE__ << ":" << __LINE__       \
                      << " -> " << cudaGetErrorString(err) << "\n";            \
            std::exit(EXIT_FAILURE);                                           \
        }                                                                      \
    } while (0)

// Phase 1: One thread per pixel calculates the Dual-Gradient Energy
__global__ void compute_energy_kernel(const unsigned char* img, int* energy, int width, int height, int channels) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    int left_x  = (x > 0) ? x - 1 : 0;
    int right_x = (x < width - 1) ? x + 1 : width - 1;
    int up_y    = (y > 0) ? y - 1 : 0;
    int down_y  = (y < height - 1) ? y + 1 : height - 1;

    int dx2 = 0, dy2 = 0;
    for (int c = 0; c < 3; c++) {
        int rx = img[(y * width + right_x) * channels + c] - img[(y * width + left_x) * channels + c];
        int ry = img[(down_y * width + x) * channels + c]  - img[(up_y * width + x) * channels + c];
        dx2 += rx * rx;
        dy2 += ry * ry;
    }
    energy[y * width + x] = dx2 + dy2;
}

// Phase 2: One thread per column calculates a single row of the DP table
__global__ void build_dp_row_kernel(const int* energy, int* dp, int width, int y) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= width) return;

    int prev_row = (y - 1) * width;
    int min_parent = dp[prev_row + x];

    if (x > 0) {
        int left = dp[prev_row + x - 1];
        if (left < min_parent) min_parent = left;
    }
    if (x < width - 1) {
        int right = dp[prev_row + x + 1];
        if (right < min_parent) min_parent = right;
    }
    dp[y * width + x] = energy[y * width + x] + min_parent;
}

// Phase 3: Single thread backtracks to avoid copying the DP table to CPU
__global__ void find_seam_kernel(const int* dp, int* seam, int width, int height) {
    int min_x = 0;
    int min_cost = dp[(height - 1) * width];

    for (int x = 1; x < width; x++) {
        int cost = dp[(height - 1) * width + x];
        if (cost < min_cost) {
            min_cost = cost;
            min_x = x;
        }
    }
    seam[height - 1] = min_x;

    for (int y = height - 1; y > 0; y--) {
        int cx = seam[y];
        int px = cx;
        int min_p = dp[(y - 1) * width + cx];

        if (cx > 0 && dp[(y - 1) * width + cx - 1] < min_p) {
            min_p = dp[(y - 1) * width + cx - 1];
            px = cx - 1;
        }
        if (cx < width - 1 && dp[(y - 1) * width + cx + 1] < min_p) {
            px = cx + 1;
        }
        seam[y - 1] = px;
    }
}

// Phase 4: Parallel pixel removal using double buffering
__global__ void remove_seam_kernel(const unsigned char* img_in, unsigned char* img_out,
                                   const int* seam, int width, int height, int channels) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int new_width = width - 1;
    if (x >= new_width || y >= height) return;

    int src_x = (x < seam[y]) ? x : x + 1;
    int dst_idx = (y * new_width + x) * channels;
    int src_idx = (y * width + src_x) * channels;

    for (int c = 0; c < channels; c++) {
        img_out[dst_idx + c] = img_in[src_idx + c];
    }
}

void cuda_warmup() {
    CUDA_CHECK(cudaFree(0));
}

// Host wrapper function called from main.cpp
void carve_seams_cuda(unsigned char* host_img, int& width, int height, int channels, int seams_to_remove) {
    size_t img_bytes = static_cast<size_t>(width) * height * channels;
    size_t grid_bytes = static_cast<size_t>(width) * height * sizeof(int);

    unsigned char *d_img_in, *d_img_out;
    int *d_energy, *d_dp, *d_seam;

    // 1. Allocate VRAM on the GPU
    CUDA_CHECK(cudaMalloc(&d_img_in, img_bytes));
    CUDA_CHECK(cudaMalloc(&d_img_out, img_bytes));
    CUDA_CHECK(cudaMalloc(&d_energy, grid_bytes));
    CUDA_CHECK(cudaMalloc(&d_dp, grid_bytes));
    CUDA_CHECK(cudaMalloc(&d_seam, height * sizeof(int)));

    // 2. Copy image from CPU RAM -> GPU VRAM once
    CUDA_CHECK(cudaMemcpy(d_img_in, host_img, img_bytes, cudaMemcpyHostToDevice));

    dim3 block2D(16, 16);
    int block1D = 256;

    // 3. Run all seam carving iterations completely on the GPU
    for (int i = 0; i < seams_to_remove; i++) {
        dim3 grid2D((width + block2D.x - 1) / block2D.x, (height + block2D.y - 1) / block2D.y);
        int grid1D = (width + block1D - 1) / block1D;

        compute_energy_kernel<<<grid2D, block2D>>>(d_img_in, d_energy, width, height, channels);

        // Copy top row of energy directly into row 0 of DP table
        CUDA_CHECK(cudaMemcpy(d_dp, d_energy, width * sizeof(int), cudaMemcpyDeviceToDevice));

        // Compute DP table row-by-row
        for (int y = 1; y < height; y++) {
            build_dp_row_kernel<<<grid1D, block1D>>>(d_energy, d_dp, width, y);
        }

        find_seam_kernel<<<1, 1>>>(d_dp, d_seam, width, height);

        dim3 gridRemove(((width - 1) + block2D.x - 1) / block2D.x, (height + block2D.y - 1) / block2D.y);
        remove_seam_kernel<<<gridRemove, block2D>>>(d_img_in, d_img_out, d_seam, width, height, channels);

        std::swap(d_img_in, d_img_out);
        width--;
    }

    // Check for any kernel errors and wait for GPU to finish before timing ends
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    // 4. Copy final carved image from GPU VRAM -> CPU RAM once
    size_t final_bytes = static_cast<size_t>(width) * height * channels;
    CUDA_CHECK(cudaMemcpy(host_img, d_img_in, final_bytes, cudaMemcpyDeviceToHost));

    // 5. Free VRAM
    CUDA_CHECK(cudaFree(d_img_in));
    CUDA_CHECK(cudaFree(d_img_out));
    CUDA_CHECK(cudaFree(d_energy));
    CUDA_CHECK(cudaFree(d_dp));
    CUDA_CHECK(cudaFree(d_seam));
}