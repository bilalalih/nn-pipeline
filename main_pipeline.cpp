/*
 * main_pipeline.cpp
 * Wires the full data pipeline to the neural network.
 *
 * Demonstrates two real-world use cases:
 *   1. Regression  — predict a continuous value from CSV features
 *   2. BTC-style   — sliding window on a price column (time series)
 *
 * Build:
 *   g++ -O2 -std=c++17 -o pipeline main_pipeline.cpp
 *
 * Run with your CSV:
 *   ./pipeline your_data.csv
 *
 * Or run without arguments to use the built-in synthetic demo.
 */

#include "csv_parser.hpp"
#include "data_cleaner.hpp"
#include "normaliser.hpp"
#include "dataset.hpp"

// ── Paste the neural_network.hpp content here (or #include it if split) ──────
#include <iostream>
#include <vector>
#include <cmath>
#include <random>
#include <cassert>
#include <iomanip>
#include <functional>
#include <string>
#include <fstream>
#include <sstream>

// ─────────────────────────────────────────────────────────────────────────────
// Neural Network (same as neural_network.cpp, refactored as includeable)
// ─────────────────────────────────────────────────────────────────────────────

struct Activation {
    std::string name;
    std::function<double(double)> fn;
    std::function<double(double)> dfn;
};

Activation sigmoid_activation() {
    return {"sigmoid",
        [](double x){ return 1.0/(1.0+std::exp(-x)); },
        [](double x){ double s=1.0/(1.0+std::exp(-x)); return s*(1-s); }};
}
Activation relu_activation() {
    return {"relu",
        [](double x){ return x>0?x:0.0; },
        [](double x){ return x>0?1.0:0.0; }};
}
Activation tanh_activation() {
    return {"tanh",
        [](double x){ return std::tanh(x); },
        [](double x){ double t=std::tanh(x); return 1-t*t; }};
}
Activation linear_activation() {
    return {"linear",
        [](double x){ return x; },
        [](double  ){ return 1.0; }};
}

struct Layer {
    int in_size, out_size;
    Activation act;
    std::vector<std::vector<double>> W, dW;
    std::vector<double> b, db, z, a, delta;

    Layer(int in, int out, Activation activation, std::mt19937& rng)
        : in_size(in), out_size(out), act(std::move(activation)),
          W(out,std::vector<double>(in,0)), dW(out,std::vector<double>(in,0)),
          b(out,0), db(out,0), z(out,0), a(out,0), delta(out,0)
    {
        double s = (act.name=="relu") ? std::sqrt(2.0/in) : std::sqrt(1.0/in);
        std::normal_distribution<double> d(0,s);
        for(auto& row:W) for(auto& w:row) w=d(rng);
    }

    const std::vector<double>& forward(const std::vector<double>& x) {
        for(int j=0;j<out_size;++j){
            z[j]=b[j];
            for(int i=0;i<in_size;++i) z[j]+=W[j][i]*x[i];
            a[j]=act.fn(z[j]);
        }
        return a;
    }

    void zero_grad(){
        for(auto& row:dW) std::fill(row.begin(),row.end(),0);
        std::fill(db.begin(),db.end(),0);
    }

    void update(double lr){
        for(int j=0;j<out_size;++j){
            b[j]-=lr*db[j];
            for(int i=0;i<in_size;++i) W[j][i]-=lr*dW[j][i];
        }
    }
};

class NeuralNetwork {
public:
    std::vector<Layer> layers;

    NeuralNetwork(const std::vector<int>& topo,
                  const std::vector<Activation>& acts,
                  unsigned seed=42)
    {
        std::mt19937 rng(seed);
        for(int l=0;l+1<(int)topo.size();++l)
            layers.emplace_back(topo[l],topo[l+1],acts[l],rng);
    }

    const std::vector<double>& forward(const std::vector<double>& x){
        const std::vector<double>* cur=&x;
        for(auto& l:layers) cur=&l.forward(*cur);
        return *cur;
    }

    double mse(const std::vector<double>& p, const std::vector<double>& t){
        double loss=0;
        for(int i=0;i<(int)p.size();++i) loss+=(p[i]-t[i])*(p[i]-t[i]);
        return loss/p.size();
    }

    void backward(const std::vector<double>& x, const std::vector<double>& target){
        // Output delta
        Layer& out=layers.back();
        for(int j=0;j<out.out_size;++j){
            double dL=2.0*(out.a[j]-target[j])/out.out_size;
            out.delta[j]=dL*out.act.dfn(out.z[j]);
        }
        // Hidden deltas
        for(int l=(int)layers.size()-2;l>=0;--l){
            Layer& cur=layers[l]; Layer& nxt=layers[l+1];
            for(int i=0;i<cur.out_size;++i){
                double s=0;
                for(int j=0;j<nxt.out_size;++j) s+=nxt.W[j][i]*nxt.delta[j];
                cur.delta[i]=s*cur.act.dfn(cur.z[i]);
            }
        }
        // Accumulate gradients
        for(int l=0;l<(int)layers.size();++l){
            Layer& ly=layers[l];
            const auto& prev=(l==0)?x:layers[l-1].a;
            for(int j=0;j<ly.out_size;++j){
                ly.db[j]+=ly.delta[j];
                for(int i=0;i<ly.in_size;++i) ly.dW[j][i]+=ly.delta[j]*prev[i];
            }
        }
    }

    // Returns {train_loss, val_loss} for the epoch
    std::pair<double,double> train_epoch(
        const Dataset& train_ds,
        const Dataset& val_ds,
        double lr,
        int batch_size,
        unsigned epoch_seed)
    {
        // ── Training ──
        BatchIterator it(train_ds, batch_size, true, epoch_seed);
        double train_loss=0; int n_batches=0;
        while(it.has_next()){
            auto [Xb,Yb]=it.next();
            for(auto& l:layers) l.zero_grad();
            double batch_loss=0;
            for(int s=0;s<(int)Xb.size();++s){
                const auto& pred=forward(Xb[s]);
                batch_loss+=mse(pred,Yb[s]);
                backward(Xb[s],Yb[s]);
            }
            // Average and update
            double scale=1.0/Xb.size();
            for(auto& ly:layers){
                for(int j=0;j<ly.out_size;++j){
                    ly.db[j]*=scale;
                    for(int i=0;i<ly.in_size;++i) ly.dW[j][i]*=scale;
                }
                ly.update(lr);
            }
            train_loss+=batch_loss/Xb.size();
            ++n_batches;
        }

        // ── Validation (no gradient updates) ──
        double val_loss=0;
        for(int s=0;s<val_ds.size();++s){
            const auto& pred=forward(val_ds.X[s]);
            val_loss+=mse(pred,val_ds.Y[s]);
        }

        return {train_loss/n_batches, val_loss/val_ds.size()};
    }

    void print_summary(int input_size) const {
        std::cout << "\n┌─────────────────────────────────────┐\n";
        std::cout <<   "│         Network Architecture        │\n";
        std::cout <<   "├─────────────────────────────────────┤\n";
        std::cout <<   "│  Input size: " << input_size;
        for(int p=std::to_string(input_size).size()+14;p<38;++p) std::cout<<' ';
        std::cout << "│\n";
        long long total=0;
        for(int l=0;l<(int)layers.size();++l){
            long long p=layers[l].in_size*layers[l].out_size+layers[l].out_size;
            total+=p;
            std::cout<<"│  Layer "<<l+1<<": "<<layers[l].in_size
                      <<" → "<<layers[l].out_size
                      <<" ["<<layers[l].act.name<<"]  params="<<p;
            std::string info="  Layer "+std::to_string(l+1)+": "
                +std::to_string(layers[l].in_size)+" -> "
                +std::to_string(layers[l].out_size)
                +" ["+layers[l].act.name+"]  params="+std::to_string(p);
            for(int p2=info.size();p2<37;++p2) std::cout<<' ';
            std::cout<<"│\n";
        }
        std::cout<<"├─────────────────────────────────────┤\n";
        std::cout<<"│  Total params: "<<total;
        for(int p=std::to_string(total).size()+16;p<38;++p) std::cout<<' ';
        std::cout<<"│\n└─────────────────────────────────────┘\n\n";
    }
};

// ─────────────────────────────────────────────────────────────────────────────
// Training loop with early stopping
// ─────────────────────────────────────────────────────────────────────────────

struct TrainConfig {
    int    max_epochs    = 500;
    double lr            = 0.01;
    int    batch_size    = 32;
    int    patience      = 20;    // early stopping: stop after N epochs with
                                  // no improvement in val loss
    double min_delta     = 1e-6;  // minimum improvement to count
    int    print_every   = 10;
};

void train(NeuralNetwork& nn,
           const SplitDataset& splits,
           const TrainConfig& cfg)
{
    std::cout << "── Training ────────────────────────────────────────────────\n";
    std::cout << "  Epochs: "      << cfg.max_epochs
              << "  LR: "          << cfg.lr
              << "  Batch: "       << cfg.batch_size
              << "  Patience: "    << cfg.patience << "\n\n";
    std::cout << std::setw(8)  << "Epoch"
              << std::setw(14) << "Train Loss"
              << std::setw(14) << "Val Loss"
              << "  Status\n";
    std::cout << std::string(50, '-') << "\n";

    double best_val   = std::numeric_limits<double>::max();
    int    no_improve = 0;

    for(int epoch=1; epoch<=cfg.max_epochs; ++epoch){
        auto [tl, vl] = nn.train_epoch(splits.train, splits.val,
                                       cfg.lr, cfg.batch_size,
                                       (unsigned)epoch);

        bool improved = (best_val - vl) > cfg.min_delta;
        if(improved){ best_val=vl; no_improve=0; }
        else         { ++no_improve; }

        if(epoch % cfg.print_every == 0 || epoch==1){
            std::cout << std::setw(8)  << epoch
                      << std::setw(14) << std::fixed << std::setprecision(6) << tl
                      << std::setw(14) << std::fixed << std::setprecision(6) << vl;
            if(improved) std::cout << "  ✓ best";
            std::cout << "\n";
        }

        if(no_improve >= cfg.patience){
            std::cout << "\n  Early stopping at epoch " << epoch
                      << " (no improvement for " << cfg.patience << " epochs)\n";
            break;
        }
    }
    std::cout << "\n  Best val loss: " << std::fixed
              << std::setprecision(6) << best_val << "\n";
}

// ─────────────────────────────────────────────────────────────────────────────
// Evaluation
// ─────────────────────────────────────────────────────────────────────────────

void evaluate(NeuralNetwork& nn,
              const Dataset& test_ds,
              const Normaliser& y_norm,
              int n_show = 10)
{
    std::cout << "\n── Test Set Evaluation ─────────────────────────────────────\n";
    double mse_sum=0, mae_sum=0;
    int n=test_ds.size();

    std::cout << std::setw(12) << "Predicted"
              << std::setw(12) << "Actual"
              << std::setw(12) << "Error\n";
    std::cout << std::string(36, '-') << "\n";

    for(int i=0;i<n;++i){
        const auto& pred_norm = nn.forward(test_ds.X[i]);
        double pred = y_norm.inverse(pred_norm[0]);
        double actual = y_norm.inverse(test_ds.Y[i][0]);
        double err = pred - actual;
        mse_sum += err*err;
        mae_sum += std::abs(err);
        if(i < n_show){
            std::cout << std::setw(12) << std::fixed << std::setprecision(4) << pred
                      << std::setw(12) << std::fixed << std::setprecision(4) << actual
                      << std::setw(12) << std::fixed << std::setprecision(4) << err
                      << "\n";
        }
    }
    if(n > n_show) std::cout << "  ... (" << n-n_show << " more rows)\n";

    std::cout << "\n  MSE (original scale): " << std::fixed
              << std::setprecision(4) << mse_sum/n << "\n";
    std::cout << "  MAE (original scale): " << std::fixed
              << std::setprecision(4) << mae_sum/n << "\n";
    std::cout << "  RMSE               : " << std::fixed
              << std::setprecision(4) << std::sqrt(mse_sum/n) << "\n";
}

// ─────────────────────────────────────────────────────────────────────────────
// Synthetic CSV generator (for demo without real data)
// ─────────────────────────────────────────────────────────────────────────────

void generate_demo_csv(const std::string& path, int n=500) {
    std::ofstream f(path);
    f << "open,high,low,close,volume\n";
    std::mt19937 rng(1);
    std::normal_distribution<double> noise(0, 0.5);
    double price = 30000.0;
    for(int i=0;i<n;++i){
        price += noise(rng) * 100;
        double o = price;
        double h = o + std::abs(noise(rng)) * 200;
        double l = o - std::abs(noise(rng)) * 200;
        double c = o + noise(rng) * 150;
        double v = 1000 + std::abs(noise(rng)) * 500;
        f << std::fixed << std::setprecision(2)
          << o << "," << h << "," << l << "," << c << "," << v << "\n";
    }
    std::cout << "[Demo] Generated synthetic OHLCV CSV: " << path
              << " (" << n << " rows)\n";
}

// ─────────────────────────────────────────────────────────────────────────────
// Main
// ─────────────────────────────────────────────────────────────────────────────

int main(int argc, char* argv[]) {

    std::string csv_path;
    bool use_demo = (argc < 2);

    if(use_demo){
        csv_path = "/tmp/demo_ohlcv.csv";
        generate_demo_csv(csv_path, 500);
    } else {
        csv_path = argv[1];
    }

    std::cout << "\n══════════════════════════════════════════════════════════\n";
    std::cout <<   "  Neural Network Training Pipeline\n";
    std::cout <<   "══════════════════════════════════════════════════════════\n\n";

    // ── 1. Parse CSV ──────────────────────────────────────────────────────────
    CSVParser parser;
    parser.load(csv_path);
    parser.preview(5);

    // Feature columns (X) and target column (Y)
    // For BTCUSD: use open, high, low, volume to predict close
    std::vector<std::string> feature_cols = {"open", "high", "low", "volume"};
    std::string target_col = "close";

    // Validate columns exist
    for(const auto& c : feature_cols)
        if(!parser.has_column(c))
            throw std::runtime_error("Column not found: " + c);

    auto X_raw = parser.get_columns(feature_cols);
    auto y_raw = parser.get_column(target_col);

    // Wrap Y as matrix for pipeline compatibility
    std::vector<std::vector<double>> Y_raw;
    for(double v : y_raw) Y_raw.push_back({v});

    std::cout << "[Pipeline] Features: " << feature_cols.size()
              << "  |  Samples: " << X_raw.size() << "\n\n";

    // ── 2. Clean ──────────────────────────────────────────────────────────────
    DataCleaner::clean(X_raw, Y_raw,
                       DataCleaner::MissingStrategy::FILL_FORWARD,
                       /*remove_constant=*/true,
                       /*outlier_std=*/4.0,
                       feature_cols);
    std::cout << "\n";

    // ── 3. Split BEFORE normalising (temporal — price data has time order) ────
    auto splits = DatasetSplitter::temporal_split(X_raw, Y_raw, 0.70, 0.15);
    std::cout << "\n";

    // ── 4. Normalise ──────────────────────────────────────────────────────────
    // Fit ONLY on training data, then apply same params to val and test.
    Normaliser x_norm(Normaliser::Method::Z_SCORE);
    Normaliser y_norm(Normaliser::Method::Z_SCORE);

    splits.train.X = x_norm.fit_transform(splits.train.X);
    splits.val.X   = x_norm.transform(splits.val.X);
    splits.test.X  = x_norm.transform(splits.test.X);

    y_norm.fit(splits.train.Y);
    splits.train.Y = y_norm.transform(splits.train.Y);
    splits.val.Y   = y_norm.transform(splits.val.Y);
    splits.test.Y  = y_norm.transform(splits.test.Y);

    std::cout << "\n";

    // ── 5. Build network ──────────────────────────────────────────────────────
    int input_dim  = splits.train.n_features();
    int output_dim = splits.train.n_outputs();

    // Architecture: input → 64 → 64 → output
    // Linear output: we're doing regression (predicting price)
    NeuralNetwork nn(
        {input_dim, 64, 64, output_dim},
        {relu_activation(), relu_activation(), linear_activation()}
    );
    nn.print_summary(input_dim);

    // ── 6. Train ──────────────────────────────────────────────────────────────
    TrainConfig cfg;
    cfg.max_epochs  = 300;
    cfg.lr          = 0.001;
    cfg.batch_size  = 32;
    cfg.patience    = 30;
    cfg.print_every = 25;

    train(nn, splits, cfg);

    // ── 7. Evaluate on test set ───────────────────────────────────────────────
    evaluate(nn, splits.test, y_norm, /*n_show=*/10);

    std::cout << "\nDone.\n\n";
    return 0;
}
