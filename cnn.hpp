#pragma once
/*
 * cnn.hpp
 *
 * Convolutional Neural Network — wires ConvLayer, MaxPoolLayer, and DenseLayer
 * into a single trainable model.
 *
 * Architecture flow:
 *
 *   Input (C×H×W)
 *       │
 *   ConvLayer(s)     ← learn spatial features
 *       │
 *   MaxPoolLayer(s)  ← downsample, build invariance
 *       │
 *   Flatten          ← (C×H×W) → flat vector  [no parameters]
 *       │
 *   DenseLayer(s)    ← classify / regress
 *       │
 *   Output
 *
 * Loss functions:
 *   MSE             — regression
 *   Cross-entropy   — multi-class classification (with softmax output)
 *
 * The network is built by adding layers in order via add_conv(), add_pool(),
 * add_dense(). The architecture is validated when build() is called, which
 * traces a dummy forward pass to compute all intermediate shapes.
 */

#include "tensor3d.hpp"
#include "activations.hpp"
#include "conv_layer.hpp"
#include "pool_layer.hpp"
#include "dense_layer.hpp"

#include <vector>
#include <memory>
#include <variant>
#include <string>
#include <stdexcept>
#include <iostream>
#include <iomanip>
#include <cmath>
#include <random>
#include <cassert>
#include <numeric>
#include <algorithm>

// ── Softmax (used for multi-class output) ─────────────────────────────────────

inline std::vector<double> softmax(const std::vector<double>& z) {
    double max_z = *std::max_element(z.begin(), z.end()); // numerical stability
    std::vector<double> out(z.size());
    double sum = 0.0;
    for (int i = 0; i < (int)z.size(); ++i) { out[i] = std::exp(z[i] - max_z); sum += out[i]; }
    for (auto& v : out) v /= sum;
    return out;
}

// ── Layer variant — conv, pool, or dense ──────────────────────────────────────

using LayerVariant = std::variant<ConvLayer, MaxPoolLayer, DenseLayer>;

enum class LayerType { Conv, Pool, Dense };

struct LayerInfo {
    LayerType type;
    std::string name;
    long long   params;
    std::string shape_out;  // e.g. "8×14×14" or "128"
};

// ── CNN ───────────────────────────────────────────────────────────────────────

class CNN {
public:
    enum class LossType { MSE, CrossEntropy };

    // ── Building API ──────────────────────────────────────────────────────────

    void add_conv(int c_in, int c_out, int kH, int kW,
                  Activation act,
                  int stride = 1, int padding = 0)
    {
        if (!built_) {
            conv_layers_.emplace_back(c_in, c_out, kH, kW, act, stride, padding, &rng_);
        }
    }

    void add_pool(int pH, int pW, int stride = -1) {
        if (!built_) pool_layers_.emplace_back(pH, pW, stride);
    }

    void add_dense(int in, int out, Activation act) {
        if (!built_) dense_layers_.emplace_back(in, out, act, rng_);
    }

    // build() traces a dummy input to verify shapes and print the summary.
    // Input shape: (C × H × W)
    void build(int C, int H, int W, LossType loss = LossType::CrossEntropy) {
        in_C_ = C; in_H_ = H; in_W_ = W;
        loss_type_ = loss;

        // Trace shapes
        layer_info_.clear();
        int cur_C = C, cur_H = H, cur_W = W;
        int ci = 0, pi = 0;

        for (auto& stage : stage_order_) {
            if (stage == 'c') {
                auto& l = conv_layers_[ci++];
                int oH = l.out_H(cur_H), oW = l.out_W(cur_W);
                layer_info_.push_back({LayerType::Conv, l.summary(), l.num_params(),
                    std::to_string(l.C_out) + "×" + std::to_string(oH) + "×" + std::to_string(oW)});
                cur_C = l.C_out; cur_H = oH; cur_W = oW;
            } else {
                auto& l = pool_layers_[pi++];
                int oH = l.out_H(cur_H), oW = l.out_W(cur_W);
                layer_info_.push_back({LayerType::Pool, l.summary(), 0,
                    std::to_string(cur_C) + "×" + std::to_string(oH) + "×" + std::to_string(oW)});
                cur_H = oH; cur_W = oW;
            }
        }

        flatten_size_ = cur_C * cur_H * cur_W;
        layer_info_.push_back({LayerType::Dense,
            "Flatten → " + std::to_string(flatten_size_), 0,
            std::to_string(flatten_size_)});

        for (auto& dl : dense_layers_)
            layer_info_.push_back({LayerType::Dense, dl.summary(), dl.num_params(),
                std::to_string(dl.out_size)});

        built_ = true;
        print_summary(C, H, W);
    }

    // Shorthand: add conv then immediately pool (common pattern)
    void add_conv_pool(int c_in, int c_out, int kH, int kW,
                       Activation act,
                       int conv_stride = 1, int conv_pad = 0,
                       int pool_H = 2, int pool_W = 2)
    {
        stage_order_ += 'c';
        stage_order_ += 'p';
        add_conv(c_in, c_out, kH, kW, act, conv_stride, conv_pad);
        add_pool(pool_H, pool_W);
    }

    void add_conv_only(int c_in, int c_out, int kH, int kW,
                       Activation act,
                       int stride = 1, int padding = 0)
    {
        stage_order_ += 'c';
        add_conv(c_in, c_out, kH, kW, act, stride, padding);
    }

    void add_pool_only(int pH, int pW, int stride = -1) {
        stage_order_ += 'p';
        add_pool(pH, pW, stride);
    }

    // ── Forward pass ──────────────────────────────────────────────────────────

    // Returns raw output vector (logits or regression values)
    std::vector<double> forward(const Tensor3D& input) {
        assert(built_);

        // Pass through conv/pool stages
        const Tensor3D* cur = &input;
        Tensor3D tmp;
        int ci = 0, pi = 0;

        for (char stage : stage_order_) {
            if (stage == 'c') {
                tmp = conv_layers_[ci++].forward(*cur);
            } else {
                tmp = pool_layers_[pi++].forward(*cur);
            }
            cur = &tmp;
        }

        // Flatten
        flat_cache_ = cur->flatten();

        // Dense head
        const std::vector<double>* d = &flat_cache_;
        std::vector<double> dtmp;
        for (auto& dl : dense_layers_) {
            dtmp = dl.forward(*d);
            d    = &dl.a;
        }

        // Apply softmax if cross-entropy (for multi-class)
        if (loss_type_ == LossType::CrossEntropy)
            output_cache_ = softmax(*d);
        else
            output_cache_ = *d;

        return output_cache_;
    }

    // ── Loss ──────────────────────────────────────────────────────────────────

    double loss(const std::vector<double>& pred,
                const std::vector<double>& target) const
    {
        assert(pred.size() == target.size());
        if (loss_type_ == LossType::MSE) {
            double s = 0;
            for (int i = 0; i < (int)pred.size(); ++i) s += (pred[i]-target[i])*(pred[i]-target[i]);
            return s / pred.size();
        } else {
            // Categorical cross-entropy: -sum(y * log(p))
            double s = 0;
            for (int i = 0; i < (int)pred.size(); ++i)
                s -= target[i] * std::log(std::max(pred[i], 1e-10));
            return s;
        }
    }

    // Predicted class index (argmax of output)
    int predict_class(const Tensor3D& input) {
        auto out = forward(input);
        return (int)(std::max_element(out.begin(), out.end()) - out.begin());
    }

    // ── Backward pass ─────────────────────────────────────────────────────────

    void backward(const Tensor3D& input, const std::vector<double>& target) {
        assert(built_);

        // ── Gradient of loss w.r.t. output ──────────────────────────────────
        // For cross-entropy + softmax: dL/dZ_out = pred - target  (clean formula)
        // For MSE:                     dL/dA_out = 2*(pred - target)/n
        std::vector<double> dout(output_cache_.size());
        if (loss_type_ == LossType::CrossEntropy) {
            for (int i = 0; i < (int)dout.size(); ++i)
                dout[i] = output_cache_[i] - target[i];
        } else {
            for (int i = 0; i < (int)dout.size(); ++i)
                dout[i] = 2.0 * (output_cache_[i] - target[i]) / dout.size();
        }

        // ── Backprop through dense layers ────────────────────────────────────
        std::vector<double> grad = dout;
        for (int l = (int)dense_layers_.size() - 1; l >= 0; --l) {
            const std::vector<double>& prev =
                (l == 0) ? flat_cache_ : dense_layers_[l-1].a;
            grad = dense_layers_[l].backward(grad, prev);
        }

        // grad is now dL/d(flat) — reshape to Tensor3D for conv backprop
        // We need the shape after the last pool/conv stage
        int ci_total = (int)conv_layers_.size() - 1;
        int pi_total = (int)pool_layers_.size() - 1;

        // Determine shape of the flattened tensor
        // (we stored it implicitly — recover from flatten_size_ and the last stage)
        Tensor3D dX_tensor = unflatten_grad(grad);

        // ── Backprop through conv/pool stages (reverse order) ────────────────
        int ci = ci_total, pi = pi_total;
        for (int s = (int)stage_order_.size() - 1; s >= 0; --s) {
            if (stage_order_[s] == 'p') {
                dX_tensor = pool_layers_[pi--].backward(dX_tensor);
            } else {
                dX_tensor = conv_layers_[ci--].backward(dX_tensor);
            }
        }
        // dX_tensor is now dL/dInput — not needed (no layer before input)
    }

    // ── Training ──────────────────────────────────────────────────────────────

    struct TrainConfig {
        int    epochs      = 10;
        double lr          = 0.001;
        int    batch_size  = 16;
        int    print_every = 1;
        bool   shuffle     = true;
    };

    void train(const std::vector<Tensor3D>&          X,
               const std::vector<std::vector<double>>& Y,
               const TrainConfig& cfg,
               const std::vector<Tensor3D>*          X_val = nullptr,
               const std::vector<std::vector<double>>* Y_val = nullptr)
    {
        assert(X.size() == Y.size());
        int n = (int)X.size();

        std::cout << "\n── Training ─────────────────────────────────────────────────\n";
        std::cout << "  Samples: " << n
                  << "  Epochs: " << cfg.epochs
                  << "  LR: "     << cfg.lr
                  << "  Batch: "  << cfg.batch_size << "\n\n";
        std::cout << std::setw(7) << "Epoch"
                  << std::setw(12) << "Train Loss"
                  << std::setw(12) << "Train Acc";
        if (X_val) std::cout << std::setw(12) << "Val Acc";
        std::cout << "\n" << std::string(50, '-') << "\n";

        std::vector<int> idx(n);
        std::iota(idx.begin(), idx.end(), 0);

        for (int epoch = 1; epoch <= cfg.epochs; ++epoch) {
            if (cfg.shuffle) std::shuffle(idx.begin(), idx.end(), rng_);

            double epoch_loss = 0.0;
            int    correct    = 0;
            int    n_batches  = 0;

            for (int start = 0; start < n; start += cfg.batch_size) {
                int end = std::min(start + cfg.batch_size, n);

                // Zero all gradients
                zero_grad();

                double batch_loss = 0.0;
                for (int s = start; s < end; ++s) {
                    int i = idx[s];
                    auto pred = forward(X[i]);
                    batch_loss += loss(pred, Y[i]);
                    backward(X[i], Y[i]);
                    if (loss_type_ == LossType::CrossEntropy) {
                        int predicted = (int)(std::max_element(pred.begin(), pred.end()) - pred.begin());
                        int actual    = (int)(std::max_element(Y[i].begin(), Y[i].end()) - Y[i].begin());
                        if (predicted == actual) ++correct;
                    }
                }

                // Average gradients and update
                double scale = 1.0 / (end - start);
                scale_grads(scale);
                update_params(cfg.lr);

                epoch_loss += batch_loss / (end - start);
                ++n_batches;
            }

            if (epoch % cfg.print_every == 0) {
                double avg_loss = epoch_loss / n_batches;
                double acc      = (loss_type_ == LossType::CrossEntropy)
                                  ? 100.0 * correct / n : 0.0;

                std::cout << std::setw(7) << epoch
                          << std::setw(12) << std::fixed << std::setprecision(4) << avg_loss
                          << std::setw(11) << std::fixed << std::setprecision(1) << acc << "%";

                if (X_val && Y_val) {
                    double val_acc = evaluate(*X_val, *Y_val);
                    std::cout << std::setw(11) << std::fixed << std::setprecision(1) << val_acc << "%";
                }
                std::cout << "\n";
            }
        }
        std::cout << std::string(50, '-') << "\n";
    }

    // ── Evaluate accuracy (%) ────────────────────────────────────────────────

    double evaluate(const std::vector<Tensor3D>&            X,
                    const std::vector<std::vector<double>>& Y)
    {
        int correct = 0;
        for (int i = 0; i < (int)X.size(); ++i) {
            auto pred  = forward(X[i]);
            int  p_cls = (int)(std::max_element(pred.begin(), pred.end()) - pred.begin());
            int  t_cls = (int)(std::max_element(Y[i].begin(), Y[i].end()) - Y[i].begin());
            if (p_cls == t_cls) ++correct;
        }
        return 100.0 * correct / X.size();
    }

private:
    std::vector<ConvLayer>   conv_layers_;
    std::vector<MaxPoolLayer> pool_layers_;
    std::vector<DenseLayer>  dense_layers_;
    std::string              stage_order_;   // e.g. "cpcp" for conv-pool-conv-pool

    bool     built_        = false;
    int      in_C_  = 0, in_H_ = 0, in_W_ = 0;
    int      flatten_size_ = 0;
    LossType loss_type_    = LossType::CrossEntropy;

    // Cached activations from forward pass (needed for backprop)
    std::vector<double> flat_cache_;
    std::vector<double> output_cache_;

    std::vector<LayerInfo> layer_info_;
    std::mt19937 rng_{42};

    // ── Helpers ───────────────────────────────────────────────────────────────

    void zero_grad() {
        for (auto& l : conv_layers_)  l.zero_grad();
        for (auto& l : dense_layers_) l.zero_grad();
    }

    void scale_grads(double s) {
        for (auto& l : conv_layers_)  l.scale_grad(s);
        for (auto& l : dense_layers_) l.scale_grad(s);
    }

    void update_params(double lr) {
        for (auto& l : conv_layers_)  l.update(lr);
        for (auto& l : dense_layers_) l.update(lr);
    }

    // Reshape the flat gradient vector back into a Tensor3D
    // The shape is determined by the last conv/pool stage output
    Tensor3D unflatten_grad(const std::vector<double>& grad) const {
        // Trace shape forward to find last conv/pool output
        int cur_C = in_C_, cur_H = in_H_, cur_W = in_W_;
        int ci = 0, pi = 0;
        for (char s : stage_order_) {
            if (s == 'c') {
                auto& l = conv_layers_[ci++];
                cur_H = l.out_H(cur_H);
                cur_W = l.out_W(cur_W);
                cur_C = l.C_out;
            } else {
                auto& l = pool_layers_[pi++];
                cur_H = l.out_H(cur_H);
                cur_W = l.out_W(cur_W);
            }
        }
        return Tensor3D::from_flat(grad, cur_C, cur_H, cur_W);
    }

    void print_summary(int C, int H, int W) const {
        long long total = 0;
        for (auto& l : layer_info_) total += l.params;

        std::cout << "\n┌──────────────────────────────────────────────────────────┐\n";
        std::cout <<   "│                   CNN Architecture                      │\n";
        std::cout <<   "├──────────────────────────────────────────────────────────┤\n";
        std::cout <<   "│  Input: " << C << "×" << H << "×" << W;
        for (int p = std::to_string(C).size()+std::to_string(H).size()+std::to_string(W).size()+10;
             p < 59; ++p) std::cout << ' ';
        std::cout << "│\n";
        std::cout <<   "├──────────────────────────────────────────────────────────┤\n";

        for (auto& l : layer_info_) {
            std::string line = "│  " + l.name + "  → " + l.shape_out;
            std::cout << line;
            for (int p = line.size(); p < 59; ++p) std::cout << ' ';
            std::cout << "│\n";
        }

        std::cout << "├──────────────────────────────────────────────────────────┤\n";
        std::string tot = "│  Total parameters: " + std::to_string(total);
        std::cout << tot;
        for (int p = tot.size(); p < 59; ++p) std::cout << ' ';
        std::cout << "│\n└──────────────────────────────────────────────────────────┘\n";
    }
};
