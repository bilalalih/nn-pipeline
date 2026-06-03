#pragma once
/*
 * csv_parser.hpp
 * Reads a CSV file into a table of strings, then lets you extract
 * named or indexed columns as doubles.
 *
 * Handles:
 *   - Optional header row
 *   - Quoted fields  ("hello, world")
 *   - Windows (CRLF) and Unix (LF) line endings
 *   - Custom delimiters (default: comma)
 */

#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include <unordered_map>
#include <stdexcept>
#include <algorithm>
#include <iostream>
#include <limits>

class CSVParser {
public:
    // Each row is a vector of string cells
    using Row    = std::vector<std::string>;
    using Table  = std::vector<Row>;

    // ── Construction ─────────────────────────────────────────────────────────

    CSVParser() = default;

    // Load from file.
    // has_header: if true, first row is treated as column names.
    // delim:      field separator character.
    void load(const std::string& filepath,
              bool has_header = true,
              char delim = ',')
    {
        std::ifstream file(filepath);
        if (!file.is_open())
            throw std::runtime_error("CSVParser: cannot open file: " + filepath);

        has_header_ = has_header;
        delim_      = delim;
        header_.clear();
        col_index_.clear();
        data_.clear();

        std::string line;
        bool first = true;

        while (std::getline(file, line)) {
            // Strip Windows carriage return
            if (!line.empty() && line.back() == '\r')
                line.pop_back();
            // Skip blank lines
            if (line.empty()) continue;

            Row row = parse_line(line, delim);

            if (first && has_header) {
                // Store header and build name → index map
                header_ = row;
                for (int i = 0; i < (int)row.size(); ++i)
                    col_index_[trim(row[i])] = i;
                first = false;
            } else {
                data_.push_back(std::move(row));
                first = false;
            }
        }

        if (data_.empty())
            throw std::runtime_error("CSVParser: file has no data rows: " + filepath);

        n_cols_ = has_header ? (int)header_.size()
                             : (int)data_[0].size();

        std::cout << "[CSVParser] Loaded \"" << filepath << "\"\n"
                  << "            Rows: "    << data_.size()
                  << "  |  Columns: "        << n_cols_ << "\n";
        if (has_header) {
            std::cout << "            Header: ";
            for (int i = 0; i < (int)header_.size(); ++i)
                std::cout << (i?", ":"") << header_[i];
            std::cout << "\n";
        }
    }

    // ── Accessors ─────────────────────────────────────────────────────────────

    int num_rows()    const { return (int)data_.size(); }
    int num_cols()    const { return n_cols_; }
    bool has_header() const { return has_header_; }

    const std::vector<std::string>& header() const { return header_; }

    // Raw string cell access
    const std::string& cell(int row, int col) const {
        return data_.at(row).at(col);
    }

    // ── Column extraction ─────────────────────────────────────────────────────

    // Extract a column by NAME as doubles.
    // bad_value: what to store when a cell can't be parsed (NaN by default).
    std::vector<double> get_column(const std::string& name,
                                   double bad_value = std::numeric_limits<double>::quiet_NaN()) const
    {
        auto it = col_index_.find(trim(name));
        if (it == col_index_.end())
            throw std::runtime_error("CSVParser: column not found: \"" + name + "\"");
        return get_column(it->second, bad_value);
    }

    // Extract a column by INDEX as doubles.
    std::vector<double> get_column(int col_idx,
                                   double bad_value = std::numeric_limits<double>::quiet_NaN()) const
    {
        std::vector<double> out;
        out.reserve(data_.size());
        for (const auto& row : data_) {
            if (col_idx >= (int)row.size()) {
                out.push_back(bad_value);
                continue;
            }
            try {
                out.push_back(std::stod(trim(row[col_idx])));
            } catch (...) {
                out.push_back(bad_value);
            }
        }
        return out;
    }

    // Extract multiple columns by name → returns (n_rows × n_cols) matrix
    std::vector<std::vector<double>> get_columns(const std::vector<std::string>& names,
                                                  double bad_value = std::numeric_limits<double>::quiet_NaN()) const
    {
        // Build column vectors first
        std::vector<std::vector<double>> cols;
        cols.reserve(names.size());
        for (const auto& n : names)
            cols.push_back(get_column(n, bad_value));

        // Transpose: result[row][col]
        int n_rows = (int)data_.size();
        int n_c    = (int)names.size();
        std::vector<std::vector<double>> result(n_rows, std::vector<double>(n_c));
        for (int r = 0; r < n_rows; ++r)
            for (int c = 0; c < n_c; ++c)
                result[r][c] = cols[c][r];
        return result;
    }

    // Extract multiple columns by index
    std::vector<std::vector<double>> get_columns(const std::vector<int>& indices,
                                                  double bad_value = std::numeric_limits<double>::quiet_NaN()) const
    {
        std::vector<std::string> names;
        for (int idx : indices) {
            if (idx < (int)header_.size())
                names.push_back(header_[idx]);
            else
                names.push_back(std::to_string(idx));
        }
        // reuse index-based extraction
        int n_rows = (int)data_.size();
        int n_c    = (int)indices.size();
        std::vector<std::vector<double>> result(n_rows, std::vector<double>(n_c));
        for (int c = 0; c < n_c; ++c) {
            auto col = get_column(indices[c], bad_value);
            for (int r = 0; r < n_rows; ++r)
                result[r][c] = col[r];
        }
        return result;
    }

    // Check if a column name exists
    bool has_column(const std::string& name) const {
        return col_index_.count(trim(name)) > 0;
    }

    // Print first n rows (for debugging)
    void preview(int n = 5) const {
        std::cout << "\n── CSV Preview (first " << n << " rows) ──\n";
        if (has_header_) {
            for (int i = 0; i < (int)header_.size(); ++i)
                std::cout << (i?",":"") << header_[i];
            std::cout << "\n";
        }
        int limit = std::min(n, (int)data_.size());
        for (int r = 0; r < limit; ++r) {
            for (int c = 0; c < (int)data_[r].size(); ++c)
                std::cout << (c?",":"") << data_[r][c];
            std::cout << "\n";
        }
        std::cout << "─────────────────────────────────\n\n";
    }

private:
    Table                             data_;
    std::vector<std::string>          header_;
    std::unordered_map<std::string,int> col_index_;
    bool has_header_ = true;
    char delim_      = ',';
    int  n_cols_     = 0;

    // Parse a single line respecting quoted fields
    static Row parse_line(const std::string& line, char delim) {
        Row fields;
        std::string field;
        bool in_quotes = false;

        for (int i = 0; i < (int)line.size(); ++i) {
            char c = line[i];
            if (c == '"') {
                if (in_quotes && i+1 < (int)line.size() && line[i+1] == '"') {
                    // Escaped quote inside quoted field
                    field += '"';
                    ++i;
                } else {
                    in_quotes = !in_quotes;
                }
            } else if (c == delim && !in_quotes) {
                fields.push_back(field);
                field.clear();
            } else {
                field += c;
            }
        }
        fields.push_back(field);
        return fields;
    }

    static std::string trim(std::string s) {
        auto l = s.find_first_not_of(" \t\r\n");
        auto r = s.find_last_not_of(" \t\r\n");
        return (l == std::string::npos) ? "" : s.substr(l, r - l + 1);
    }
};
