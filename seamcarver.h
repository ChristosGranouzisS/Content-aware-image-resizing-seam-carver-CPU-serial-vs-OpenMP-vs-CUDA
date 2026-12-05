//
// Created by Christos on 6/18/2026.
//

#ifndef UNTITLED_SEAMCARVER_H
#define UNTITLED_SEAMCARVER_H

#include <vector>
#include <cmath>
#include <algorithm>
#include <cstring>
#include <utility>

class seamcarver {
private:
    int width, height, channels;
    unsigned char* imagedata;
    unsigned char* next_imagedata;
    std::vector<unsigned char> buffer;
    std::vector<int> energymap;
    std::vector<int> table;

    inline int getindex(int x, int y) const {
        return y * width + x;
    }

    int computeenergy(int x, int y) const {
        int left_x  = (x > 0) ? x - 1 : 0;
        int right_x = (x < width - 1) ? x + 1 : width - 1;
        int up_y    = (y > 0) ? y - 1 : 0;
        int down_y  = (y < height - 1) ? y + 1 : height - 1;

        int dxs = 0;
        int dys = 0;

        for (int c = 0; c < 3; c++) {
            int index_left  = (y * width + left_x) * channels + c;
            int index_right = (y * width + right_x) * channels + c;
            int index_up    = (up_y * width + x) * channels + c;
            int index_down  = (down_y * width + x) * channels + c;

            int rx = imagedata[index_right] - imagedata[index_left];
            int ry = imagedata[index_down]  - imagedata[index_up];

            dxs += (rx * rx);
            dys += (ry * ry);
        }
        return dxs + dys;
    }

    std::vector<int> findseam() const {
        std::vector<int> seam(height);
        int mincost = table[getindex(0, height - 1)];
        int minx = 0;

        for (int x = 1; x < width; x++) {
            int currentcost = table[getindex(x, height - 1)];
            if (currentcost < mincost) {
                mincost = currentcost;
                minx = x;
            }
        }
        seam[height - 1] = minx;

        for (int y = height - 1; y > 0; y--) {
            int currentx = seam[y];
            int parentx = currentx;
            int minparentcost = table[getindex(currentx, y - 1)];

            if (currentx > 0) {
                int costleft = table[getindex(currentx - 1, y - 1)];
                if (costleft < minparentcost) {
                    minparentcost = costleft;
                    parentx = currentx - 1;
                }
            }
            if (currentx < width - 1) {
                int costright = table[getindex(currentx + 1, y - 1)];
                if (costright < minparentcost) {
                    minparentcost = costright;
                    parentx = currentx + 1;
                }
            }
            seam[y - 1] = parentx;
        }
        return seam;
    }

    // Parallel double-buffered seam removal using memcpy
    void removepixels(const std::vector<int>& seam) {
        int new_width = width - 1;

#pragma omp parallel for schedule(static)
        for (int y = 0; y < height; y++) {
            int seamx = seam[y];
            const unsigned char* src_row = imagedata + static_cast<size_t>(y) * width * channels;
            unsigned char* dst_row = next_imagedata + static_cast<size_t>(y) * new_width * channels;

            // Copy pixels to the left of the seam
            if (seamx > 0) {
                std::memcpy(dst_row, src_row, static_cast<size_t>(seamx) * channels);
            }
            // Copy pixels to the right of the seam
            int right_count = new_width - seamx;
            if (right_count > 0) {
                std::memcpy(dst_row + static_cast<size_t>(seamx) * channels,src_row + static_cast<size_t>(seamx + 1) * channels,static_cast<size_t>(right_count) * channels);
            }
        }

        std::swap(imagedata, next_imagedata);
        width = new_width;
    }

public:
    seamcarver(unsigned char* img, int w, int h, int c)
            : imagedata(img), width(w), height(h), channels(c) {
        energymap.resize(static_cast<size_t>(width) * height);
        table.resize(static_cast<size_t>(width) * height);
        buffer.resize(static_cast<size_t>(width) * height * channels);
        next_imagedata = buffer.data();
    }

    void calculateallenergy() {
#pragma omp parallel for schedule(static)
        for (int y = 0; y < height; y++) {
            for (int x = 0; x < width; x++) {
                energymap[getindex(x, y)] = computeenergy(x, y);
            }
        }
    }

    void buildtable() {
        std::memcpy(table.data(), energymap.data(), static_cast<size_t>(width) * sizeof(int));

        for (int y = 1; y < height; ++y) {
            const int* prev_row = table.data() + static_cast<size_t>(y - 1) * width;
            const int* energy_row = energymap.data() + static_cast<size_t>(y) * width;
            int* curr_row = table.data() + static_cast<size_t>(y) * width;

            for (int x = 0; x < width; x++) {
                int minparentcost = prev_row[x];
                if (x > 0 && prev_row[x - 1] < minparentcost) {
                    minparentcost = prev_row[x - 1];
                }
                if (x < width - 1 && prev_row[x + 1] < minparentcost) {
                    minparentcost = prev_row[x + 1];
                }
                curr_row[x] = energy_row[x] + minparentcost;
            }
        }
    }

    void removeverticalseam() {
        calculateallenergy();
        buildtable();
        std::vector<int> seam = findseam();
        removepixels(seam);
    }

    int getwidth() const { return width; }
    int getheight() const { return height; }
    unsigned char* getimagedata() const { return imagedata; }
};

#endif //UNTITLED_SEAMCARVER_H
