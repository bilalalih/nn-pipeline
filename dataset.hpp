#pragma once
/*
 * dataset.hpp
 * Handles train / validation / test splitting, shuffling, and batching.
 *
 * Why split?
 *
 *   TRAIN  (e.g. 70%): The network sees this and adjusts weights.
 *   VAL    (e.g. 15%): You check this every epoch. No weight updates.
 *                      Tells you when the network stops generalising
 *                      (overfitting) — this is when you stop training.
 *   TEST   (e.g. 15%): Touched ONCE at the very end. The true score.
 *                      Never use test loss to make any training decisions.
 *
 * Why shuffle?
 *   If your CSV is sorted by time, the first 70% is old data and the
 *   last 30% is recent. The network only learns old patterns.
 *   Random shuffle ensures all splits are representative.
 *   EXCEPTION: time-series forecasting — DO NOT shuffle. Use
 *   temporal_split() instead which respects time order.
 */

#include <vector>
#include <algorithm>
#include <random>
#include <stdexcept>
#include <iostream>
#include <numeric>
#include <cassert>

struct Dataset {
    std::vector<std::vector<double>> X;   // inputs  (n_rows × n_features)
    std::vector<std::vector<double>> Y;   // targets (n_rows × n_outputs)

    int size()       const { return (int)X.size(); }
    bool empty()     const { return X.empty(); }
    int n_features() const { return X.empty() ? 0 : (int)X[0].size(); }
    int n_outputs()  const { return Y.empty() ? 0 : (int)Y[0].size(); }
};

struct SplitDataset {
    Dataset train;
    Dataset val;
    Dataset test;
};

// ── Batch iterator ────────────────────────────────────────────────────────────
// Lets you iterate over a dataset in mini-batches cleanly.
//
// Usage:
//   BatchIterator it(train, batch_size, shuffle=true, seed=42);
//   while (it.has_next()) {
//       auto [X_batch, Y_batch] = it.next();
//       // ... train on batch
//   }

class BatchIterator {
public:
    BatchIterator(const Dataset& ds, int batch_size,
                  bool shuffle = true, unsigned seed = 42)
        : ds_(ds), batch_size_(batch_size), pos_(0)
    {
        indices_.resize(ds.size());
        std::iota(indices_.begin(), indices_.end(), 0);
        if (shuffle) {
            std::mt19937 rng(seed);
            std::shuffle(indices_.begin(), indices_.end(), rng);
        }
    }

    bool has_next() const { return pos_ < (int)indices_.size(); }

    // Returns the next batch as {X_batch, Y_batch}
    std::pair<std::vector<std::vector<double>>,
              std::vector<std::vector<double>>> next()
    {
        int end = std::min(pos_ + batch_size_, (int)indices_.size());
        std::vector<std::vector<double>> X_batch, Y_batch;
        for (int i = pos_; i < end; ++i) {
            X_batch.push_back(ds_.X[indices_[i]]);
            Y_batch.push_back(ds_.Y[indices_[i]]);
        }
        pos_ = end;
        return {X_batch, Y_batch};
    }

    void reset(unsigned seed = 42, bool shuffle = true) {
        pos_ = 0;
        if (shuffle) {
            std::mt19937 rng(seed);
            std::shuffle(indices_.begin(), indices_.end(), rng);
        }
    }

    int num_batches() const {
        return ((int)indices_.size() + batch_size_ - 1) / batch_size_;
    }

private:
    const Dataset& ds_;
    int batch_size_;
    int pos_;
    std::vector<int> indices_;
};

// ── Splitter ──────────────────────────────────────────────────────────────────

class DatasetSplitter {
public:
    // Random split — use for non-time-series data
    static SplitDataset random_split(
        const std::vector<std::vector<double>>& X,
        const std::vector<std::vector<double>>& Y,
        double train_frac = 0.70,
        double val_frac   = 0.15,
        // test_frac is implied: 1 - train - val
        unsigned seed = 42)
    {
        assert(X.size() == Y.size());
        int n = (int)X.size();
        double test_frac = 1.0 - train_frac - val_frac;
        if (test_frac < 0.0)
            throw std::runtime_error("train_frac + val_frac must be <= 1.0");

        // Build shuffled index list
        std::vector<int> idx(n);
        std::iota(idx.begin(), idx.end(), 0);
        std::mt19937 rng(seed);
        std::shuffle(idx.begin(), idx.end(), rng);

        int n_train = (int)(n * train_frac);
        int n_val   = (int)(n * val_frac);
        // n_test = remainder

        SplitDataset out;
        for (int i = 0; i < n; ++i) {
            int r = idx[i];
            if (i < n_train) {
                out.train.X.push_back(X[r]);
                out.train.Y.push_back(Y[r]);
            } else if (i < n_train + n_val) {
                out.val.X.push_back(X[r]);
                out.val.Y.push_back(Y[r]);
            } else {
                out.test.X.push_back(X[r]);
                out.test.Y.push_back(Y[r]);
            }
        }

        print_split(out, "random");
        return out;
    }

    // Temporal split — preserves time order. Use for BTCUSD, sensor logs, etc.
    // Train = first train_frac rows, Val = next, Test = last.
    // DO NOT shuffle time-series data.
    static SplitDataset temporal_split(
        const std::vector<std::vector<double>>& X,
        const std::vector<std::vector<double>>& Y,
        double train_frac = 0.70,
        double val_frac   = 0.15)
    {
        assert(X.size() == Y.size());
        int n = (int)X.size();
        int n_train = (int)(n * train_frac);
        int n_val   = (int)(n * val_frac);

        SplitDataset out;
        for (int i = 0; i < n; ++i) {
            if (i < n_train) {
                out.train.X.push_back(X[i]);
                out.train.Y.push_back(Y[i]);
            } else if (i < n_train + n_val) {
                out.val.X.push_back(X[i]);
                out.val.Y.push_back(Y[i]);
            } else {
                out.test.X.push_back(X[i]);
                out.test.Y.push_back(Y[i]);
            }
        }

        print_split(out, "temporal");
        return out;
    }

    // Build a sliding-window dataset from a time series.
    // Useful for predicting the next value from the past `window` values.
    //
    // E.g. window=4, horizon=1 on [1,2,3,4,5,6]:
    //   X[0]=[1,2,3,4]  Y[0]=[5]
    //   X[1]=[2,3,4,5]  Y[1]=[6]
    static std::pair<std::vector<std::vector<double>>,
                     std::vector<std::vector<double>>>
    sliding_window(const std::vector<double>& series,
                   int window,
                   int horizon = 1)
    {
        std::vector<std::vector<double>> X, Y;
        int n = (int)series.size();
        for (int i = 0; i + window + horizon <= n; ++i) {
            std::vector<double> x(series.begin() + i,
                                  series.begin() + i + window);
            std::vector<double> y(series.begin() + i + window,
                                  series.begin() + i + window + horizon);
            X.push_back(x);
            Y.push_back(y);
        }
        std::cout << "[Dataset] Sliding window: window=" << window
                  << " horizon=" << horizon
                  << " → " << X.size() << " samples\n";
        return {X, Y};
    }

    // Multi-feature sliding window: each timestep has multiple features.
    // series: (n_timesteps × n_features)
    // target_col: which column of the NEXT timestep(s) to predict
    static std::pair<std::vector<std::vector<double>>,
                     std::vector<std::vector<double>>>
    sliding_window_multivariate(
        const std::vector<std::vector<double>>& series,
        int window,
        int target_col,
        int horizon = 1)
    {
        std::vector<std::vector<double>> X, Y;
        int n        = (int)series.size();
        int n_feats  = series.empty() ? 0 : (int)series[0].size();

        for (int i = 0; i + window + horizon <= n; ++i) {
            // Flatten window × features into one input vector
            std::vector<double> x;
            x.reserve(window * n_feats);
            for (int t = i; t < i + window; ++t)
                for (double v : series[t]) x.push_back(v);

            // Target: value of target_col at next horizon steps
            std::vector<double> y;
            for (int t = i + window; t < i + window + horizon; ++t)
                y.push_back(series[t][target_col]);

            X.push_back(x);
            Y.push_back(y);
        }
        std::cout << "[Dataset] Multivariate sliding window: "
                  << "window=" << window << " features=" << n_feats
                  << " horizon=" << horizon
                  << " → " << X.size() << " samples  "
                  << "input_dim=" << (window * n_feats) << "\n";
        return {X, Y};
    }

private:
    static void print_split(const SplitDataset& s, const std::string& type) {
        std::cout << "[Dataset] " << type << " split:\n"
                  << "          Train: " << s.train.size()
                  << "  Val: "           << s.val.size()
                  << "  Test: "          << s.test.size()
                  << "  (total: "
                  << s.train.size() + s.val.size() + s.test.size() << ")\n";
    }
};
