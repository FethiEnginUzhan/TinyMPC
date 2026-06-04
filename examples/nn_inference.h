// nn_inference.h — single-file C++ wrapper for residual NN
// 3 -> 16 -> 16 -> 3, Tanh activations
// Input:  velocity (vx, vy, vz)
// Output: residual force (3-d)

#ifndef NN_INFERENCE_H
#define NN_INFERENCE_H

#include <cmath>
#include "nn_weights.h"

// Forward pass — birebir Python eşdeğeri
static inline void nn_inference(const float* x_in, float* y_out) {
    float x_norm[3], h0[16], h1[16];

    // Normalize input
    for (int i = 0; i < 3; ++i) {
        x_norm[i] = (x_in[i] - NN_X_MEAN[i]) / NN_X_STD[i];
    }

    // Layer 0: 3 -> 16, tanh
    for (int i = 0; i < 16; ++i) {
        float s = NN_B0[i];
        for (int j = 0; j < 3; ++j) {
            s += NN_W0[i][j] * x_norm[j];
        }
        h0[i] = std::tanh(s);
    }

    // Layer 1: 16 -> 16, tanh
    for (int i = 0; i < 16; ++i) {
        float s = NN_B1[i];
        for (int j = 0; j < 16; ++j) {
            s += NN_W1[i][j] * h0[j];
        }
        h1[i] = std::tanh(s);
    }

    // Layer 2: 16 -> 3, linear, then denormalize
    for (int i = 0; i < 3; ++i) {
        float s = NN_B2[i];
        for (int j = 0; j < 16; ++j) {
            s += NN_W2[i][j] * h1[j];
        }
        y_out[i] = s * NN_Y_STD[i] + NN_Y_MEAN[i];
    }
}

#endif
