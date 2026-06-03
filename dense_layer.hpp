#pragma once
/*
 * dense_layer.hpp
 *
 * Fully-connected (dense) layer — same as in neural_network.cpp
 * but refactored to work with flat vectors in the CNN pipeline.
 *
 * Sits after Flatten in a CNN to produce the final class scores.
 */

#include "activations.hpp"
#include <vector>
#include <random>
#include <cassert>
#include <cmath>
#include <string>
#include <algorithm>

class DenseLayer {
public:
    int in_size, out_size;
    Activation act;

    std::vector<std::vector<double>> W, dW;   // W[out][in]
    std::vector<double>              b, db;
    std::vector<double>              z, a, delta;

    DenseLayer(int in, int out, Activation activation, std::mt19937& rng)
        : in_size(in), out_size(out), act(std::move(activation)),
          W(out, std::vector<double>(in, 0.0)),
          dW(out, std::vector<double>(in, 0.0)),
          b(out, 0.0), db(out, 0.0),
          z(out, 0.0), a(out, 0.0), delta(out, 0.0)
    {
        double stddev = (act.name == "relu" || act.name == "leaky_relu")
                        ? std::sqrt(2.0 / in)
                        : std::sqrt(1.0 / in);
        std::normal_distribution<double> dist(0.0, stddev);
        for (auto& row : W)
            for (auto& w : row)
                w = dist(rng);
    }

    const std::vector<double>& forward(const std::vector<double>& input) {
        assert((int)input.size() == in_size);
        for (int j = 0; j < out_size; ++j) {
            z[j] = b[j];
            for (int i = 0; i < in_size; ++i)
                z[j] += W[j][i] * input[i];
            a[j] = act.fn(z[j]);
        }
        return a;
    }

    // upstream_delta: dL/dA (from the next layer or loss)
    // Returns: dL/dX to pass to the previous layer
    std::vector<double> backward(const std::vector<double>& upstream_delta,
                                 const std::vector<double>& prev_a)
    {
        // delta = upstream * sigma'(z)
        for (int j = 0; j < out_size; ++j)
            delta[j] = upstream_delta[j] * act.dfn(z[j]);

        // Accumulate gradients
        for (int j = 0; j < out_size; ++j) {
            db[j] += delta[j];
            for (int i = 0; i < in_size; ++i)
                dW[j][i] += delta[j] * prev_a[i];
        }

        // Pass gradient back to previous layer
        std::vector<double> dX(in_size, 0.0);
        for (int i = 0; i < in_size; ++i)
            for (int j = 0; j < out_size; ++j)
                dX[i] += W[j][i] * delta[j];
        return dX;
    }

    void update(double lr) {
        for (int j = 0; j < out_size; ++j) {
            b[j] -= lr * db[j];
            for (int i = 0; i < in_size; ++i)
                W[j][i] -= lr * dW[j][i];
        }
    }

    void zero_grad() {
        for (auto& row : dW) std::fill(row.begin(), row.end(), 0.0);
        std::fill(db.begin(), db.end(), 0.0);
    }

    void scale_grad(double s) {
        for (auto& row : dW) for (auto& v : row) v *= s;
        for (auto& v : db) v *= s;
    }

    long long num_params() const {
        return (long long)in_size * out_size + out_size;
    }

    std::string summary() const {
        return "Dense(" + std::to_string(in_size) + "→" + std::to_string(out_size)
             + ", act=" + act.name
             + ", params=" + std::to_string(num_params()) + ")";
    }
};
