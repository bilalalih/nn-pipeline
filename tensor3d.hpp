#pragma once
/*
 * tensor3d.hpp
 *
 * A 3D tensor: (channels × height × width)
 * This is the data format that flows through every CNN layer.
 *
 * Layout: data[c][h][w]
 *
 * Why channels-first?
 *   Standard in most frameworks (PyTorch uses CHW).
 *   Each "channel" is a complete 2D feature map.
 *   A conv layer reads all input channels and writes all output channels,
 *   so indexing by channel first keeps related data together.
 */

#include <vector>
#include <cassert>
#include <cmath>
#include <stdexcept>
#include <iostream>
#include <iomanip>
#include <algorithm>
#include <numeric>

struct Tensor3D {
    int C, H, W;                              // channels, height, width
    std::vector<std::vector<std::vector<double>>> data;  // data[c][h][w]

    // ── Construction ─────────────────────────────────────────────────────────

    Tensor3D() : C(0), H(0), W(0) {}

    Tensor3D(int c, int h, int w, double fill = 0.0)
        : C(c), H(h), W(w),
          data(c, std::vector<std::vector<double>>(h, std::vector<double>(w, fill)))
    {}

    // Build from a flat vector (e.g. after loading image pixels)
    // Expects values in channel-major order: all of channel 0, then channel 1…
    static Tensor3D from_flat(const std::vector<double>& flat, int c, int h, int w) {
        assert((int)flat.size() == c * h * w);
        Tensor3D t(c, h, w);
        int idx = 0;
        for (int ch = 0; ch < c; ++ch)
            for (int row = 0; row < h; ++row)
                for (int col = 0; col < w; ++col)
                    t.data[ch][row][col] = flat[idx++];
        return t;
    }

    // Flatten to a 1D vector (used when passing into dense layers)
    std::vector<double> flatten() const {
        std::vector<double> out;
        out.reserve(C * H * W);
        for (int c = 0; c < C; ++c)
            for (int h = 0; h < H; ++h)
                for (int w = 0; w < W; ++w)
                    out.push_back(data[c][h][w]);
        return out;
    }

    // ── Accessors ─────────────────────────────────────────────────────────────

    double& at(int c, int h, int w)             { return data[c][h][w]; }
    double  at(int c, int h, int w) const       { return data[c][h][w]; }
    int     size() const                        { return C * H * W;     }

    void fill(double v) {
        for (auto& ch : data)
            for (auto& row : ch)
                std::fill(row.begin(), row.end(), v);
    }

    // ── Debug ─────────────────────────────────────────────────────────────────

    void print(const std::string& label = "") const {
        if (!label.empty()) std::cout << label << " [" << C << "×" << H << "×" << W << "]:\n";
        for (int c = 0; c < C; ++c) {
            std::cout << "  channel " << c << ":\n";
            for (int h = 0; h < H; ++h) {
                std::cout << "    ";
                for (int w = 0; w < W; ++w)
                    std::cout << std::setw(8) << std::fixed
                              << std::setprecision(3) << data[c][h][w];
                std::cout << "\n";
            }
        }
    }
};
