#pragma once
/*
 * activations.hpp
 * Activation functions usable by both dense and conv layers.
 * Each struct carries the function and its derivative (needed for backprop).
 */

#include <cmath>
#include <string>
#include <functional>

struct Activation {
    std::string name;
    std::function<double(double)> fn;
    std::function<double(double)> dfn;  // derivative w.r.t. pre-activation z
};

inline Activation relu() {
    return {"relu",
        [](double x){ return x > 0.0 ? x : 0.0; },
        [](double x){ return x > 0.0 ? 1.0 : 0.0; }};
}

inline Activation sigmoid() {
    return {"sigmoid",
        [](double x){ return 1.0 / (1.0 + std::exp(-x)); },
        [](double x){ double s = 1.0/(1.0+std::exp(-x)); return s*(1.0-s); }};
}

inline Activation tanh_act() {
    return {"tanh",
        [](double x){ return std::tanh(x); },
        [](double x){ double t = std::tanh(x); return 1.0 - t*t; }};
}

inline Activation linear() {
    return {"linear",
        [](double x){ return x; },
        [](double  ){ return 1.0; }};
}

inline Activation leaky_relu(double alpha = 0.01) {
    return {"leaky_relu",
        [alpha](double x){ return x > 0.0 ? x : alpha * x; },
        [alpha](double x){ return x > 0.0 ? 1.0 : alpha; }};
}
