#pragma once
/*
 * conv_layer.hpp
 *
 * 2D Convolutional Layer — the core building block of a CNN.
 *
 * ── What convolution does ────────────────────────────────────────────────────
 *
 * A filter (kernel) is a small weight matrix, e.g. 3×3.
 * It slides across the input feature map and at each position computes
 * a dot product between the filter weights and the local patch of input.
 * The result at each position becomes one value in the output feature map.
 *
 * Visually (3×3 filter, stride 1, no padding, 5×5 input → 3×3 output):
 *
 *   Input (5×5):          Filter (3×3):
 *   ┌─────────────┐       ┌───────────┐
 *   │ . . . . .   │       │  w w w    │
 *   │ . ╔═══╗ .   │  ✕    │  w w w    │  → one output value
 *   │ . ║ P ║ .   │       │  w w w    │
 *   │ . ╚═══╝ .   │       └───────────┘
 *   │ . . . . .   │
 *   └─────────────┘
 *   The ╔═══╗ box slides across every valid position.
 *
 * For multiple input channels (C_in), the filter has depth C_in:
 *   filter shape: (C_in × kH × kW)
 *   Each output channel uses one such filter, summing across all C_in slices.
 *
 * ── Parameters ───────────────────────────────────────────────────────────────
 *
 *   W[out_ch][in_ch][kh][kw]  — filter weights
 *   b[out_ch]                 — one bias per output channel
 *
 *   Total params = C_out × C_in × kH × kW  +  C_out
 *
 * ── Output size formula ──────────────────────────────────────────────────────
 *
 *   out_H = floor((in_H + 2*pad - kH) / stride) + 1
 *   out_W = floor((in_W + 2*pad - kW) / stride) + 1
 *
 * ── Padding ──────────────────────────────────────────────────────────────────
 *
 *   padding=0 (valid): output shrinks. 5×5 input + 3×3 filter → 3×3 output.
 *   padding=1 (same):  output same size as input (for stride=1, kH=kW=3).
 *   "same" padding formula: pad = (k - 1) / 2
 *
 * ── Backprop through convolution ─────────────────────────────────────────────
 *
 *   Three gradients needed:
 *
 *   dL/dW[f][c][kh][kw] = sum over (h,w) of  dL/dZ[f][h][w] * input[c][h*s+kh][w*s+kw]
 *                          (correlate input with upstream gradient)
 *
 *   dL/db[f]            = sum over (h,w) of  dL/dZ[f][h][w]
 *
 *   dL/dX[c][h][w]      = sum over (f,kh,kw) of  dL/dZ[f][(h-kh)/s][(w-kw)/s] * W[f][c][kh][kw]
 *                          (full convolution of upstream gradient with flipped filter)
 *                          This is what gets passed to the previous layer.
 */

#include "tensor3d.hpp"
#include "activations.hpp"
#include <vector>
#include <random>
#include <cassert>
#include <string>
#include <iostream>

class ConvLayer {
public:
    // Shape
    int C_in, C_out;   // input/output channels
    int kH,   kW;      // kernel (filter) height and width
    int stride;
    int padding;

    // Parameters:  W[out_ch][in_ch][kh][kw],  b[out_ch]
    using Filter4D = std::vector<std::vector<std::vector<std::vector<double>>>>;
    Filter4D W, dW;
    std::vector<double> b, db;

    Activation act;

    // Cached for backprop
    Tensor3D input_cache;   // padded input from forward pass
    Tensor3D z_cache;       // pre-activation output
    Tensor3D a_cache;       // post-activation output (= layer output)

    // ── Constructor ───────────────────────────────────────────────────────────

    ConvLayer(int c_in, int c_out, int kernel_h, int kernel_w,
              Activation activation,
              int stride_ = 1, int padding_ = 0,
              std::mt19937* rng = nullptr)
        : C_in(c_in), C_out(c_out), kH(kernel_h), kW(kernel_w),
          stride(stride_), padding(padding_), act(std::move(activation))
    {
        // Allocate weights and gradients
        W  = Filter4D(C_out, std::vector<std::vector<std::vector<double>>>(
                      C_in,  std::vector<std::vector<double>>(
                      kH,    std::vector<double>(kW, 0.0))));
        dW = W;  // same shape, zero-init
        b.assign(C_out, 0.0);
        db.assign(C_out, 0.0);

        // He initialisation (good for ReLU)
        double fan_in = C_in * kH * kW;
        double stddev = std::sqrt(2.0 / fan_in);
        std::mt19937 local_rng(42);
        std::mt19937& gen = rng ? *rng : local_rng;
        std::normal_distribution<double> dist(0.0, stddev);

        for (auto& f : W)
            for (auto& c : f)
                for (auto& row : c)
                    for (auto& v : row)
                        v = dist(gen);
    }

    // ── Output size helpers ───────────────────────────────────────────────────

    int out_H(int in_H) const { return (in_H + 2*padding - kH) / stride + 1; }
    int out_W(int in_W) const { return (in_W + 2*padding - kW) / stride + 1; }

    long long num_params() const {
        return (long long)C_out * C_in * kH * kW + C_out;
    }

    // ── Forward pass ──────────────────────────────────────────────────────────

    const Tensor3D& forward(const Tensor3D& input) {
        assert(input.C == C_in);

        // 1. Pad input if needed
        Tensor3D padded = pad(input, padding);
        input_cache = padded;

        int oH = out_H(input.H);
        int oW = out_W(input.W);

        z_cache = Tensor3D(C_out, oH, oW, 0.0);
        a_cache = Tensor3D(C_out, oH, oW, 0.0);

        // 2. Slide each filter across the padded input
        for (int f = 0; f < C_out; ++f) {
            for (int oh = 0; oh < oH; ++oh) {
                for (int ow = 0; ow < oW; ++ow) {
                    double sum = b[f];
                    // Dot product over (C_in × kH × kW) patch
                    for (int c = 0; c < C_in; ++c)
                        for (int kh = 0; kh < kH; ++kh)
                            for (int kw = 0; kw < kW; ++kw)
                                sum += W[f][c][kh][kw]
                                     * padded.at(c, oh*stride + kh, ow*stride + kw);
                    z_cache.at(f, oh, ow) = sum;
                    a_cache.at(f, oh, ow) = act.fn(sum);
                }
            }
        }
        return a_cache;
    }

    // ── Backward pass ─────────────────────────────────────────────────────────
    // upstream_grad: dL/dA (same shape as a_cache, C_out × oH × oW)
    // Returns:       dL/dX (same shape as original input, C_in × iH × iW)

    Tensor3D backward(const Tensor3D& upstream_grad) {
        int oH = upstream_grad.H;
        int oW = upstream_grad.W;
        // input_cache is the PADDED input
        int pH = input_cache.H;
        int pW = input_cache.W;
        // original (un-padded) input dimensions
        int iH = pH - 2 * padding;
        int iW = pW - 2 * padding;

        // dL/dZ = upstream_grad * sigma'(z)  (elementwise)
        Tensor3D dZ(C_out, oH, oW);
        for (int f = 0; f < C_out; ++f)
            for (int oh = 0; oh < oH; ++oh)
                for (int ow = 0; ow < oW; ++ow)
                    dZ.at(f, oh, ow) = upstream_grad.at(f, oh, ow)
                                     * act.dfn(z_cache.at(f, oh, ow));

        // dL/dW  and  dL/db
        for (int f = 0; f < C_out; ++f) {
            for (int oh = 0; oh < oH; ++oh) {
                for (int ow = 0; ow < oW; ++ow) {
                    double d = dZ.at(f, oh, ow);
                    db[f] += d;
                    for (int c = 0; c < C_in; ++c)
                        for (int kh = 0; kh < kH; ++kh)
                            for (int kw = 0; kw < kW; ++kw)
                                dW[f][c][kh][kw] += d
                                    * input_cache.at(c, oh*stride + kh, ow*stride + kw);
                }
            }
        }

        // dL/dX (padded)
        Tensor3D dX_padded(C_in, pH, pW, 0.0);
        for (int f = 0; f < C_out; ++f)
            for (int oh = 0; oh < oH; ++oh)
                for (int ow = 0; ow < oW; ++ow) {
                    double d = dZ.at(f, oh, ow);
                    for (int c = 0; c < C_in; ++c)
                        for (int kh = 0; kh < kH; ++kh)
                            for (int kw = 0; kw < kW; ++kw)
                                dX_padded.at(c, oh*stride+kh, ow*stride+kw) += W[f][c][kh][kw] * d;
                }

        // Remove padding from dX to get original input gradient
        return unpad(dX_padded, padding, iH, iW);
    }

    // ── Parameter update (SGD) ────────────────────────────────────────────────

    void update(double lr) {
        for (int f = 0; f < C_out; ++f) {
            b[f] -= lr * db[f];
            for (int c = 0; c < C_in; ++c)
                for (int kh = 0; kh < kH; ++kh)
                    for (int kw = 0; kw < kW; ++kw)
                        W[f][c][kh][kw] -= lr * dW[f][c][kh][kw];
        }
    }

    void zero_grad() {
        for (auto& f : dW)
            for (auto& c : f)
                for (auto& row : c)
                    std::fill(row.begin(), row.end(), 0.0);
        std::fill(db.begin(), db.end(), 0.0);
    }

    void scale_grad(double s) {
        for (auto& f : dW)
            for (auto& c : f)
                for (auto& row : c)
                    for (auto& v : row) v *= s;
        for (auto& v : db) v *= s;
    }

    std::string summary() const {
        return "Conv(" + std::to_string(C_in) + "→" + std::to_string(C_out)
             + ", k=" + std::to_string(kH) + "×" + std::to_string(kW)
             + ", s=" + std::to_string(stride)
             + ", p=" + std::to_string(padding)
             + ", act=" + act.name
             + ", params=" + std::to_string(num_params()) + ")";
    }

private:
    // Zero-pad a tensor by `p` on all spatial sides
    static Tensor3D pad(const Tensor3D& x, int p) {
        if (p == 0) return x;
        Tensor3D out(x.C, x.H + 2*p, x.W + 2*p, 0.0);
        for (int c = 0; c < x.C; ++c)
            for (int h = 0; h < x.H; ++h)
                for (int w = 0; w < x.W; ++w)
                    out.at(c, h+p, w+p) = x.at(c, h, w);
        return out;
    }

    // Remove padding from a gradient tensor
    static Tensor3D unpad(const Tensor3D& x, int p, int orig_H, int orig_W) {
        if (p == 0) return x;
        Tensor3D out(x.C, orig_H, orig_W);
        for (int c = 0; c < x.C; ++c)
            for (int h = 0; h < orig_H; ++h)
                for (int w = 0; w < orig_W; ++w)
                    out.at(c, h, w) = x.at(c, h+p, w+p);
        return out;
    }
};
