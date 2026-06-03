#pragma once
/*
 * pool_layer.hpp
 *
 * Max Pooling Layer
 *
 * ── What pooling does ────────────────────────────────────────────────────────
 *
 * Pooling reduces the spatial dimensions (H × W) of a feature map.
 * Max pooling takes the maximum value from each non-overlapping window.
 *
 * Visually (2×2 pool, stride 2, 4×4 input → 2×2 output):
 *
 *   Input:              Output:
 *   ┌───┬───┬───┬───┐   ┌───┬───┐
 *   │ 1 │ 3 │ 2 │ 4 │   │ 3 │ 4 │    max(1,3,5,6)=6? No:
 *   ├───┼───┼───┼───┤   ├───┼───┤    top-left  2×2: max(1,3,5,6)=6
 *   │ 5 │ 6 │ 1 │ 2 │   │ 6 │ 4 │    top-right 2×2: max(2,4,1,2)=4
 *   ├───┼───┼───┼───┤   └───┴───┘
 *   │ 2 │ 1 │ 3 │ 4 │
 *   ├───┼───┼───┼───┤
 *   │ 0 │ 3 │ 1 │ 2 │
 *   └───┴───┴───┴───┘
 *   (bottom half omitted for brevity)
 *
 * ── Why pool? ────────────────────────────────────────────────────────────────
 *
 * 1. Reduces computation: fewer values → fewer multiplications in later layers
 * 2. Spatial invariance: a feature detected slightly off-centre still fires
 * 3. Prevents overfitting: smaller representation, less to memorise
 *
 * ── Backprop through max pooling ─────────────────────────────────────────────
 *
 * Only the position that held the maximum gets the gradient.
 * All other positions in that window receive gradient = 0.
 *
 * We store a "mask" during the forward pass recording which position was
 * the max. During backward, we route the upstream gradient to that position.
 *
 *   dL/dX[c][h][w] = dL/dOut[c][oh][ow]   if (h,w) was the max
 *                  = 0                     otherwise
 */

#include "tensor3d.hpp"
#include <vector>
#include <limits>
#include <cassert>
#include <string>

class MaxPoolLayer {
public:
    int pool_H, pool_W, stride;

    // Mask: mask[c][oh][ow] = {h_max, w_max} in the input
    using Mask = std::vector<std::vector<std::vector<std::pair<int,int>>>>;
    Mask mask;

    int cached_in_H = 0, cached_in_W = 0, cached_C = 0;

    MaxPoolLayer(int ph, int pw, int s = -1)
        : pool_H(ph), pool_W(pw), stride(s < 0 ? ph : s)
        // default stride = pool size (non-overlapping windows)
    {}

    int out_H(int in_H) const { return (in_H - pool_H) / stride + 1; }
    int out_W(int in_W) const { return (in_W - pool_W) / stride + 1; }

    // ── Forward ───────────────────────────────────────────────────────────────

    Tensor3D forward(const Tensor3D& input) {
        cached_in_H = input.H;
        cached_in_W = input.W;
        cached_C    = input.C;

        int oH = out_H(input.H);
        int oW = out_W(input.W);

        Tensor3D output(input.C, oH, oW);
        mask = Mask(input.C,
                    std::vector<std::vector<std::pair<int,int>>>(oH,
                    std::vector<std::pair<int,int>>(oW, {0,0})));

        for (int c = 0; c < input.C; ++c) {
            for (int oh = 0; oh < oH; ++oh) {
                for (int ow = 0; ow < oW; ++ow) {
                    double max_val = std::numeric_limits<double>::lowest();
                    int    max_h = 0, max_w = 0;

                    for (int ph = 0; ph < pool_H; ++ph) {
                        for (int pw = 0; pw < pool_W; ++pw) {
                            int ih = oh * stride + ph;
                            int iw = ow * stride + pw;
                            double v = input.at(c, ih, iw);
                            if (v > max_val) {
                                max_val = v;
                                max_h   = ih;
                                max_w   = iw;
                            }
                        }
                    }
                    output.at(c, oh, ow)  = max_val;
                    mask[c][oh][ow]        = {max_h, max_w};
                }
            }
        }
        return output;
    }

    // ── Backward ──────────────────────────────────────────────────────────────

    Tensor3D backward(const Tensor3D& upstream_grad) {
        int oH = upstream_grad.H;
        int oW = upstream_grad.W;

        Tensor3D dX(cached_C, cached_in_H, cached_in_W, 0.0);

        for (int c = 0; c < cached_C; ++c)
            for (int oh = 0; oh < oH; ++oh)
                for (int ow = 0; ow < oW; ++ow) {
                    auto [h, w] = mask[c][oh][ow];
                    dX.at(c, h, w) += upstream_grad.at(c, oh, ow);
                }

        return dX;
    }

    std::string summary() const {
        return "MaxPool(" + std::to_string(pool_H) + "×" + std::to_string(pool_W)
             + ", stride=" + std::to_string(stride) + ", params=0)";
    }
};
