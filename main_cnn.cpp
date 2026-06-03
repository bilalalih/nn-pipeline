/*
 * main_cnn.cpp
 *
 * Demonstrates the CNN on two tasks:
 *
 *   DEMO 1 — Shape classifier (8×8 synthetic images, 3 classes)
 *            Learns to distinguish horizontal bars, vertical bars, and diagonals.
 *            Small enough to train fast, real enough to show CNN behaviour.
 *
 *   DEMO 2 — Architecture printout of a LeNet-5 style network
 *             (the classic MNIST architecture, not trained — just shows
 *              how to compose layers for a real dataset)
 */

#include "cnn.hpp"
#include <iostream>
#include <vector>
#include <random>
#include <iomanip>
#include <cmath>

// ── Synthetic dataset generator ───────────────────────────────────────────────
//
// Generates 8×8 single-channel images with three pattern classes:
//
//   Class 0 — Horizontal bar:  a row of 1s across the middle
//   Class 1 — Vertical bar:    a column of 1s down the centre
//   Class 2 — Diagonal:        1s along the main diagonal
//
// Each image has Gaussian noise added so the network can't just memorise pixels.

struct SyntheticDataset {
    std::vector<Tensor3D>             images;
    std::vector<std::vector<double>>  labels;   // one-hot, 3 classes
    int n_classes = 3;
};

SyntheticDataset make_dataset(int n_per_class, unsigned seed = 0) {
    std::mt19937 rng(seed);
    std::normal_distribution<double> noise(0.0, 0.15);

    SyntheticDataset ds;
    const int H = 8, W = 8;

    auto one_hot = [&](int c) {
        std::vector<double> v(3, 0.0); v[c] = 1.0; return v;
    };

    for (int cls = 0; cls < 3; ++cls) {
        for (int n = 0; n < n_per_class; ++n) {
            Tensor3D img(1, H, W, 0.0);

            if (cls == 0) {
                // Horizontal bar at a random row
                int row = 2 + (rng() % 4);
                for (int w = 0; w < W; ++w) img.at(0, row, w) = 1.0;
            } else if (cls == 1) {
                // Vertical bar at a random column
                int col = 2 + (rng() % 4);
                for (int h = 0; h < H; ++h) img.at(0, h, col) = 1.0;
            } else {
                // Main diagonal (with small offset)
                int offset = (int)(rng() % 3) - 1;
                for (int i = 0; i < H; ++i) {
                    int j = i + offset;
                    if (j >= 0 && j < W) img.at(0, i, j) = 1.0;
                }
            }

            // Add noise
            for (int h = 0; h < H; ++h)
                for (int w = 0; w < W; ++w)
                    img.at(0, h, w) = std::max(0.0, std::min(1.0, img.at(0, h, w) + noise(rng)));

            ds.images.push_back(img);
            ds.labels.push_back(one_hot(cls));
        }
    }
    return ds;
}

// ── Shuffle dataset in-place ───────────────────────────────────────────────────

void shuffle_dataset(SyntheticDataset& ds, unsigned seed) {
    int n = (int)ds.images.size();
    std::vector<int> idx(n);
    std::iota(idx.begin(), idx.end(), 0);
    std::mt19937 rng(seed);
    std::shuffle(idx.begin(), idx.end(), rng);
    std::vector<Tensor3D>            imgs(n);
    std::vector<std::vector<double>> lbls(n);
    for (int i = 0; i < n; ++i) { imgs[i] = ds.images[idx[i]]; lbls[i] = ds.labels[idx[i]]; }
    ds.images = imgs; ds.labels = lbls;
}

// ── Print one image as ASCII ───────────────────────────────────────────────────

void print_image(const Tensor3D& img, const std::string& label = "") {
    if (!label.empty()) std::cout << "  " << label << "\n";
    for (int h = 0; h < img.H; ++h) {
        std::cout << "  ";
        for (int w = 0; w < img.W; ++w) {
            double v = img.at(0, h, w);
            std::cout << (v > 0.5 ? "██" : "░░");
        }
        std::cout << "\n";
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// DEMO 1 — Shape classifier
// ─────────────────────────────────────────────────────────────────────────────

void demo_shape_classifier() {
    std::cout << "\n══════════════════════════════════════════════════════════════\n";
    std::cout <<   "  DEMO 1: Shape Classifier  (8×8 images, 3 classes)\n";
    std::cout <<   "══════════════════════════════════════════════════════════════\n";

    // Show sample images
    std::cout << "\n  Sample training images:\n\n";
    auto samples = make_dataset(1, 99);
    print_image(samples.images[0], "Class 0 — Horizontal bar");
    std::cout << "\n";
    print_image(samples.images[1], "Class 1 — Vertical bar");
    std::cout << "\n";
    print_image(samples.images[2], "Class 2 — Diagonal");
    std::cout << "\n";

    // Generate dataset: 200 per class = 600 total
    auto full = make_dataset(200, 0);
    shuffle_dataset(full, 42);
    int n = (int)full.images.size();   // 600

    // Split 80/20 train/val
    int n_train = n * 4 / 5;
    std::vector<Tensor3D>            X_train(full.images.begin(), full.images.begin() + n_train);
    std::vector<std::vector<double>> Y_train(full.labels.begin(), full.labels.begin() + n_train);
    std::vector<Tensor3D>            X_val  (full.images.begin() + n_train, full.images.end());
    std::vector<std::vector<double>> Y_val  (full.labels.begin() + n_train, full.labels.end());

    // ── Build CNN ─────────────────────────────────────────────────────────────
    //
    // Architecture:
    //   Input:  1×8×8
    //   Conv1:  8 filters, 3×3, pad=1 → 8×8×8   (same padding keeps spatial size)
    //   Pool1:  2×2 max pool           → 8×4×4
    //   Conv2:  16 filters, 3×3, pad=1 → 16×4×4
    //   Pool2:  2×2 max pool            → 16×2×2
    //   Flatten:                        → 64
    //   Dense1: 64 → 32, ReLU
    //   Dense2: 32 → 3,  (softmax applied by CNN internaly)

    CNN cnn;
    cnn.add_conv_pool(1,  8,  3, 3, relu(), 1, 1);   // conv1 + pool1
    cnn.add_conv_pool(8,  16, 3, 3, relu(), 1, 1);   // conv2 + pool2
    cnn.add_dense(64, 32, relu());
    cnn.add_dense(32,  3, linear());                  // raw logits → softmax in CNN
    cnn.build(1, 8, 8, CNN::LossType::CrossEntropy);

    // ── Train ─────────────────────────────────────────────────────────────────
    CNN::TrainConfig cfg;
    cfg.epochs      = 30;
    cfg.lr          = 0.005;
    cfg.batch_size  = 16;
    cfg.print_every = 5;
    cfg.shuffle     = true;

    cnn.train(X_train, Y_train, cfg, &X_val, &Y_val);

    // ── Final evaluation ──────────────────────────────────────────────────────
    double train_acc = cnn.evaluate(X_train, Y_train);
    double val_acc   = cnn.evaluate(X_val, Y_val);
    std::cout << "\n  Final train accuracy: " << std::fixed << std::setprecision(1)
              << train_acc << "%\n";
    std::cout << "  Final val accuracy:   " << std::fixed << std::setprecision(1)
              << val_acc << "%\n";

    // ── Show some predictions ─────────────────────────────────────────────────
    std::vector<std::string> class_names = {"Horizontal", "Vertical", "Diagonal"};
    std::cout << "\n  Sample predictions on validation set:\n";
    std::cout << "  ┌────────────┬────────────┬────────────┐\n";
    std::cout << "  │  Predicted │   Actual   │  Correct?  │\n";
    std::cout << "  ├────────────┼────────────┼────────────┤\n";
    for (int i = 0; i < std::min(8, (int)X_val.size()); ++i) {
        int pred   = cnn.predict_class(X_val[i]);
        int actual = (int)(std::max_element(Y_val[i].begin(), Y_val[i].end()) - Y_val[i].begin());
        std::cout << "  │ " << std::setw(10) << class_names[pred]
                  << " │ " << std::setw(10) << class_names[actual]
                  << " │ " << std::setw(10) << (pred==actual ? "✓" : "✗")
                  << " │\n";
    }
    std::cout << "  └────────────┴────────────┴────────────┘\n";
}

// ─────────────────────────────────────────────────────────────────────────────
// DEMO 2 — LeNet-5 style architecture (not trained, just architecture demo)
// ─────────────────────────────────────────────────────────────────────────────

void demo_lenet_architecture() {
    std::cout << "\n══════════════════════════════════════════════════════════════\n";
    std::cout <<   "  DEMO 2: LeNet-5 Architecture  (MNIST-style, 28×28 input)\n";
    std::cout <<   "══════════════════════════════════════════════════════════════\n";
    std::cout << "\n  This is the classic 1998 architecture by LeCun et al.\n";
    std::cout << "  Input: 1×28×28 greyscale digit images, 10 output classes.\n";

    CNN lenet;
    // C1: 1 → 6 feature maps, 5×5 kernels
    lenet.add_conv_pool(1,  6,  5, 5, tanh_act(), 1, 0, 2, 2);
    // C3: 6 → 16 feature maps, 5×5 kernels
    lenet.add_conv_pool(6,  16, 5, 5, tanh_act(), 1, 0, 2, 2);
    // Fully connected head
    lenet.add_dense(400, 120, tanh_act());
    lenet.add_dense(120, 84,  tanh_act());
    lenet.add_dense(84,  10,  linear());
    lenet.build(1, 28, 28, CNN::LossType::CrossEntropy);

    std::cout << "\n  To train on real MNIST:\n";
    std::cout << "  1. Download MNIST CSV from: https://www.kaggle.com/datasets/oddrationale/mnist-in-csv\n";
    std::cout << "  2. Parse with csv_parser.hpp (each row = 784 pixel values + label)\n";
    std::cout << "  3. Reshape each row into Tensor3D(1, 28, 28)\n";
    std::cout << "  4. Normalise pixels: divide by 255.0\n";
    std::cout << "  5. Call lenet.train(X_train, Y_train, cfg)\n";
}

// ─────────────────────────────────────────────────────────────────────────────

int main() {
    demo_shape_classifier();
    demo_lenet_architecture();
    std::cout << "\nDone.\n\n";
    return 0;
}
