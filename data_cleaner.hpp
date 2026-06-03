#pragma once
/*
 * data_cleaner.hpp
 * Handles missing values, constant columns, and basic outlier detection.
 *
 * Works on a matrix:  std::vector<std::vector<double>>  (rows × cols)
 *
 * Strategy options for missing values:
 *   REMOVE_ROW   - drop the entire row (safest, loses data)
 *   FILL_MEAN    - replace NaN with column mean
 *   FILL_MEDIAN  - replace NaN with column median
 *   FILL_ZERO    - replace NaN with 0.0
 *   FILL_FORWARD - carry the last valid value forward (good for time series)
 */

#include <vector>
#include <string>
#include <cmath>
#include <algorithm>
#include <stdexcept>
#include <iostream>
#include <numeric>
#include <limits>

class DataCleaner {
public:
    enum class MissingStrategy {
        REMOVE_ROW,
        FILL_MEAN,
        FILL_MEDIAN,
        FILL_ZERO,
        FILL_FORWARD
    };

    struct CleanReport {
        int original_rows;
        int rows_removed;
        int cells_filled;
        int constant_cols_removed;
        std::vector<int> removed_col_indices;
    };

    // ── Main entry point ─────────────────────────────────────────────────────
    //
    // Cleans X (features) and Y (targets) together so row removal stays in sync.
    // col_names is optional — used only for reporting.

    static CleanReport clean(
        std::vector<std::vector<double>>& X,
        std::vector<std::vector<double>>& Y,
        MissingStrategy strategy = MissingStrategy::FILL_MEAN,
        bool remove_constant_cols = true,
        double outlier_std = 0.0,        // 0 = disabled; e.g. 4.0 clips at 4σ
        const std::vector<std::string>& col_names = {})
    {
        CleanReport report{};
        report.original_rows = (int)X.size();

        if (X.empty()) return report;

        int n_cols = (int)X[0].size();

        // ── Step 1: Handle missing values ─────────────────────────────────
        if (strategy == MissingStrategy::REMOVE_ROW) {
            remove_nan_rows(X, Y, report);
        } else {
            fill_missing(X, strategy, report);
            // Y missing values: always fill with mean (targets shouldn't be NaN
            // in real data — flag it loudly)
            CleanReport dummy;
            fill_missing(Y, MissingStrategy::FILL_MEAN, dummy);
            if (dummy.cells_filled > 0)
                std::cerr << "[DataCleaner] WARNING: " << dummy.cells_filled
                          << " missing values found in target (Y) — filled with mean.\n"
                          << "              Check your data — target NaNs usually mean bad rows.\n";
        }

        // ── Step 2: Clip outliers (optional) ──────────────────────────────
        if (outlier_std > 0.0)
            clip_outliers(X, outlier_std);

        // ── Step 3: Remove constant columns ───────────────────────────────
        if (remove_constant_cols)
            remove_constant_columns(X, report, col_names);

        report.rows_removed = report.original_rows - (int)X.size();

        print_report(report, col_names);
        return report;
    }

    // Overload: clean X only (when Y is handled separately)
    static CleanReport clean(
        std::vector<std::vector<double>>& X,
        MissingStrategy strategy = MissingStrategy::FILL_MEAN,
        bool remove_constant_cols = true,
        double outlier_std = 0.0,
        const std::vector<std::string>& col_names = {})
    {
        std::vector<std::vector<double>> dummy_Y;
        return clean(X, dummy_Y, strategy, remove_constant_cols, outlier_std, col_names);
    }

private:
    // ── Missing value helpers ─────────────────────────────────────────────────

    static bool is_nan(double v) { return std::isnan(v); }

    static void remove_nan_rows(std::vector<std::vector<double>>& X,
                                 std::vector<std::vector<double>>& Y,
                                 CleanReport& report)
    {
        std::vector<std::vector<double>> clean_X, clean_Y;
        bool has_Y = !Y.empty();
        for (int r = 0; r < (int)X.size(); ++r) {
            bool bad = false;
            for (double v : X[r]) if (is_nan(v)) { bad = true; break; }
            if (!bad && has_Y && r < (int)Y.size())
                for (double v : Y[r]) if (is_nan(v)) { bad = true; break; }
            if (!bad) {
                clean_X.push_back(X[r]);
                if (has_Y && r < (int)Y.size())
                    clean_Y.push_back(Y[r]);
            }
        }
        X = std::move(clean_X);
        if (has_Y) Y = std::move(clean_Y);
    }

    static void fill_missing(std::vector<std::vector<double>>& X,
                              MissingStrategy strategy,
                              CleanReport& report)
    {
        if (X.empty()) return;
        int n_cols = (int)X[0].size();

        for (int c = 0; c < n_cols; ++c) {
            // Collect valid values for this column
            std::vector<double> valid;
            for (auto& row : X)
                if (c < (int)row.size() && !is_nan(row[c]))
                    valid.push_back(row[c]);

            double fill_val = 0.0;
            if (strategy == MissingStrategy::FILL_MEAN && !valid.empty()) {
                fill_val = std::accumulate(valid.begin(), valid.end(), 0.0) / valid.size();
            } else if (strategy == MissingStrategy::FILL_MEDIAN && !valid.empty()) {
                std::sort(valid.begin(), valid.end());
                fill_val = valid[valid.size() / 2];
            } else if (strategy == MissingStrategy::FILL_ZERO) {
                fill_val = 0.0;
            }

            double last_valid = fill_val; // for FILL_FORWARD

            for (auto& row : X) {
                if (c >= (int)row.size()) continue;
                if (is_nan(row[c])) {
                    if (strategy == MissingStrategy::FILL_FORWARD)
                        row[c] = last_valid;
                    else
                        row[c] = fill_val;
                    ++report.cells_filled;
                } else {
                    last_valid = row[c];
                }
            }
        }
    }

    // ── Outlier clipping ──────────────────────────────────────────────────────
    // Clips values beyond mean ± k*std to the boundary value.
    // Does NOT remove rows — just clamps extreme values.

    static void clip_outliers(std::vector<std::vector<double>>& X, double k) {
        if (X.empty()) return;
        int n_cols = (int)X[0].size();
        int clipped = 0;
        for (int c = 0; c < n_cols; ++c) {
            std::vector<double> vals;
            for (auto& row : X) if (c < (int)row.size()) vals.push_back(row[c]);
            double mean = std::accumulate(vals.begin(), vals.end(), 0.0) / vals.size();
            double var  = 0.0;
            for (double v : vals) var += (v - mean) * (v - mean);
            double std  = std::sqrt(var / vals.size());
            double lo = mean - k * std, hi = mean + k * std;
            for (auto& row : X) {
                if (c >= (int)row.size()) continue;
                if (row[c] < lo) { row[c] = lo; ++clipped; }
                if (row[c] > hi) { row[c] = hi; ++clipped; }
            }
        }
        if (clipped > 0)
            std::cout << "[DataCleaner] Clipped " << clipped
                      << " outlier values at " << k << "σ\n";
    }

    // ── Constant column removal ───────────────────────────────────────────────
    // A column with zero variance gives the network no information — remove it.

    static void remove_constant_columns(std::vector<std::vector<double>>& X,
                                         CleanReport& report,
                                         const std::vector<std::string>& col_names)
    {
        if (X.empty()) return;
        int n_cols = (int)X[0].size();
        std::vector<int> keep;

        for (int c = 0; c < n_cols; ++c) {
            double first = X[0][c];
            bool constant = true;
            for (auto& row : X) {
                if (c < (int)row.size() && row[c] != first) {
                    constant = false; break;
                }
            }
            if (constant) {
                report.removed_col_indices.push_back(c);
                report.constant_cols_removed++;
            } else {
                keep.push_back(c);
            }
        }

        if (!report.removed_col_indices.empty()) {
            for (auto& row : X) {
                std::vector<double> new_row;
                for (int c : keep) if (c < (int)row.size()) new_row.push_back(row[c]);
                row = std::move(new_row);
            }
        }
    }

    static void print_report(const CleanReport& r,
                              const std::vector<std::string>& col_names)
    {
        std::cout << "[DataCleaner] Clean complete:\n"
                  << "              Original rows : " << r.original_rows << "\n"
                  << "              Rows removed  : " << r.rows_removed  << "\n"
                  << "              Cells filled  : " << r.cells_filled  << "\n"
                  << "              Const cols rm : " << r.constant_cols_removed << "\n";
        if (!r.removed_col_indices.empty()) {
            std::cout << "              Removed cols  : ";
            for (int i = 0; i < (int)r.removed_col_indices.size(); ++i) {
                int idx = r.removed_col_indices[i];
                if (idx < (int)col_names.size())
                    std::cout << (i?", ":"") << col_names[idx];
                else
                    std::cout << (i?", ":"") << "col[" << idx << "]";
            }
            std::cout << "\n";
        }
    }
};
