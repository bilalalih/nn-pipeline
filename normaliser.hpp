#pragma once
/*
 * normaliser.hpp
 * Scales features to a consistent range before training.
 *
 * Why normalise?
 *   If feature A is in [0, 1] and feature B is in [0, 100000],
 *   the network's weights for B need to be 100000x smaller to have the
 *   same effect. Gradient descent struggles badly with this mismatch —
 *   the loss landscape becomes a narrow ravine instead of a bowl.
 *   Normalising puts all features on equal footing.
 *
 * Two strategies:
 *
 *   MIN-MAX  →  x' = (x - min) / (max - min)   →  output in [0, 1]
 *   Use when: output layer is sigmoid, data has no extreme outliers.
 *
 *   Z-SCORE  →  x' = (x - mean) / std           →  output ~ N(0,1)
 *   Use when: output layer is linear (regression), data has outliers,
 *             or you're using tanh/ReLU hidden layers.
 *
 * CRITICAL: fit() is called ONLY on training data.
 *           transform() is called on train, val, AND test using the
 *           SAME parameters. Never fit on val/test — that's data leakage.
 *
 * inverse_transform() converts predictions back to original scale.
 */

#include <vector>
#include <string>
#include <cmath>
#include <stdexcept>
#include <iostream>
#include <numeric>
#include <limits>

class Normaliser {
public:
    enum class Method { MIN_MAX, Z_SCORE };

    Normaliser() = default;
    explicit Normaliser(Method m) : method_(m) {}

    // ── Fit: compute parameters from training data ────────────────────────────
    // X: (n_rows × n_cols)
    void fit(const std::vector<std::vector<double>>& X) {
        if (X.empty()) throw std::runtime_error("Normaliser::fit — empty dataset");
        int n_cols = (int)X[0].size();
        min_.assign(n_cols, std::numeric_limits<double>::max());
        max_.assign(n_cols, std::numeric_limits<double>::lowest());
        mean_.assign(n_cols, 0.0);
        std_ .assign(n_cols, 1.0);
        fitted_ = true;
        n_cols_ = n_cols;

        // Pass 1: min, max, mean
        for (const auto& row : X) {
            for (int c = 0; c < n_cols; ++c) {
                double v = row[c];
                if (v < min_[c]) min_[c] = v;
                if (v > max_[c]) max_[c] = v;
                mean_[c] += v;
            }
        }
        int n = (int)X.size();
        for (int c = 0; c < n_cols; ++c) mean_[c] /= n;

        // Pass 2: std
        if (method_ == Method::Z_SCORE) {
            for (const auto& row : X)
                for (int c = 0; c < n_cols; ++c)
                    std_[c] += (row[c] - mean_[c]) * (row[c] - mean_[c]);
            for (int c = 0; c < n_cols; ++c) {
                std_[c] = std::sqrt(std_[c] / n);
                if (std_[c] < 1e-8) std_[c] = 1.0; // constant column guard
            }
        }

        print_stats();
    }

    // Fit on a single column vector (convenient for Y)
    void fit(const std::vector<double>& v) {
        std::vector<std::vector<double>> wrapped;
        for (double x : v) wrapped.push_back({x});
        fit(wrapped);
    }

    // ── Transform ─────────────────────────────────────────────────────────────
    std::vector<std::vector<double>> transform(
        const std::vector<std::vector<double>>& X) const
    {
        check_fitted();
        auto out = X;
        for (auto& row : out) {
            if ((int)row.size() != n_cols_)
                throw std::runtime_error("Normaliser::transform — column count mismatch");
            for (int c = 0; c < n_cols_; ++c)
                row[c] = scale(row[c], c);
        }
        return out;
    }

    // Transform a single row (for inference on one sample)
    std::vector<double> transform(const std::vector<double>& row) const {
        check_fitted();
        if ((int)row.size() != n_cols_)
            throw std::runtime_error("Normaliser::transform — column count mismatch");
        std::vector<double> out(n_cols_);
        for (int c = 0; c < n_cols_; ++c) out[c] = scale(row[c], c);
        return out;
    }

    // Convenience: fit then transform in one call (training data only)
    std::vector<std::vector<double>> fit_transform(
        const std::vector<std::vector<double>>& X)
    {
        fit(X);
        return transform(X);
    }

    // ── Inverse transform ─────────────────────────────────────────────────────
    // Convert a normalised value back to original scale.
    // Use this on predictions before reporting them.
    double inverse(double v_scaled, int col = 0) const {
        check_fitted();
        if (method_ == Method::MIN_MAX) {
            double range = max_[col] - min_[col];
            return (range < 1e-8) ? min_[col] : v_scaled * range + min_[col];
        } else {
            return v_scaled * std_[col] + mean_[col];
        }
    }

    std::vector<double> inverse(const std::vector<double>& v_scaled) const {
        check_fitted();
        std::vector<double> out(v_scaled.size());
        for (int c = 0; c < (int)v_scaled.size(); ++c)
            out[c] = inverse(v_scaled[c], c);
        return out;
    }

    // ── Accessors ─────────────────────────────────────────────────────────────
    double col_min (int c) const { return min_[c];  }
    double col_max (int c) const { return max_[c];  }
    double col_mean(int c) const { return mean_[c]; }
    double col_std (int c) const { return std_[c];  }
    Method method()        const { return method_;  }
    bool   is_fitted()     const { return fitted_;  }

private:
    Method method_ = Method::MIN_MAX;
    bool   fitted_ = false;
    int    n_cols_ = 0;

    std::vector<double> min_, max_, mean_, std_;

    double scale(double v, int c) const {
        if (method_ == Method::MIN_MAX) {
            double range = max_[c] - min_[c];
            return (range < 1e-8) ? 0.0 : (v - min_[c]) / range;
        } else {
            return (v - mean_[c]) / std_[c];
        }
    }

    void check_fitted() const {
        if (!fitted_)
            throw std::runtime_error("Normaliser: call fit() before transform()");
    }

    void print_stats() const {
        std::string method_str = (method_ == Method::MIN_MAX) ? "min-max" : "z-score";
        std::cout << "[Normaliser] Fitted (" << method_str << ") on "
                  << n_cols_ << " column(s):\n";
        for (int c = 0; c < n_cols_; ++c) {
            std::cout << "             col[" << c << "]: "
                      << "min=" << min_[c] << "  max=" << max_[c]
                      << "  mean=" << mean_[c] << "  std=" << std_[c] << "\n";
        }
    }
};
