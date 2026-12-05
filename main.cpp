#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

#include <iostream>
#include <vector>
#include <cstring>
#include <chrono>
#include <omp.h>
#include "seamcarver.h"

// Forward declaration for your upcoming cuda_seamcarver.cu file
void carve_seams_cuda(unsigned char* host_img, int& width, int height, int channels, int seams_to_remove);
void cuda_warmup();

int main() {
    int width, height, channels;
    const int APP_CHANNELS = 3;
    unsigned char* imgdata = stbi_load("testimage.jpg", &width, &height, &channels, APP_CHANNELS);

    if (imgdata == nullptr) {
        std::cerr << "Error loading image\n";
        return 1;
    }

    std::cout << "Loaded image: " << width << "x" << height
              << " (original channels: " << channels << ", using: " << APP_CHANNELS << ")\n";

    size_t totalbytes = static_cast<size_t>(width) * height * APP_CHANNELS;
    std::vector<unsigned char> original(totalbytes);
    std::memcpy(original.data(), imgdata, totalbytes);
    stbi_image_free(imgdata);

    const int pixelstoremove = 200;
    std::cout << "Benchmarking " << pixelstoremove << " vertical seams...\n\n";

    int max_threads = omp_get_num_procs();
    // =========================================================
    // 1. SEQUENTIAL CPU (1 thread)
    // =========================================================
    std::vector<unsigned char> img_seq = original;
    omp_set_num_threads(1);
    seamcarver carver_seq(img_seq.data(), width, height, APP_CHANNELS);

    auto start_seq = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < pixelstoremove; i++) {
        carver_seq.removeverticalseam();
    }
    auto end_seq = std::chrono::high_resolution_clock::now();
    double ms_seq = std::chrono::duration<double, std::milli>(end_seq - start_seq).count();

    stbi_write_png("carved_seq.png", carver_seq.getwidth(), height, APP_CHANNELS,
                   carver_seq.getimagedata(), carver_seq.getwidth() * APP_CHANNELS);

    // =========================================================
    // 2. OPENMP CPU (All available threads)
    // =========================================================
    std::vector<unsigned char> img_omp = original;

    omp_set_num_threads(max_threads);
    seamcarver carver_omp(img_omp.data(), width, height, APP_CHANNELS);

    auto start_omp = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < pixelstoremove; i++) {
        carver_omp.removeverticalseam();
    }
    auto end_omp = std::chrono::high_resolution_clock::now();
    double ms_omp = std::chrono::duration<double, std::milli>(end_omp - start_omp).count();

    stbi_write_png("carved_omp.png", carver_omp.getwidth(), height, APP_CHANNELS,
                   carver_omp.getimagedata(), carver_omp.getwidth() * APP_CHANNELS);

    // =========================================================
    // 3. CUDA GPU (Uncomment once seamcarver_cuda.cu is added)
    // =========================================================

    std::vector<unsigned char> img_cuda = original;
    int cuda_width = width;
    cuda_warmup();
    auto start_cuda = std::chrono::high_resolution_clock::now();
    carve_seams_cuda(img_cuda.data(), cuda_width, height, APP_CHANNELS, pixelstoremove);
    auto end_cuda = std::chrono::high_resolution_clock::now();
    double ms_cuda = std::chrono::duration<double, std::milli>(end_cuda - start_cuda).count();

    stbi_write_png("carved_cuda.png", cuda_width, height, APP_CHANNELS,
                   img_cuda.data(), cuda_width * APP_CHANNELS);


    // =========================================================
    // BENCHMARK SUMMARY
    // =========================================================
    std::cout << "========================================\n";
    std::cout << "1. CPU Sequential (1 thread):  " << ms_seq << " ms\n";
    std::cout << "2. CPU OpenMP (" << max_threads << " threads):    " << ms_omp << " ms"
              << " (" << (ms_seq / ms_omp) << "x speedup)\n";
     std::cout << "3. CUDA GPU (RTX 2080):        " << ms_cuda << " ms"
               << " (" << (ms_seq / ms_cuda) << "x speedup)\n";
    std::cout << "========================================\n";

    return 0;
}