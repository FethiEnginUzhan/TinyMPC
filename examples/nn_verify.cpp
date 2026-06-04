#define NSTATES 12
#define NINPUTS 4
#define NHORIZON 10
#define NTOTAL 301

#include <iostream>
#include <cmath>
#include <tinympc/tiny_api.hpp>
#include "problem_data/quadrotor_20hz_params.hpp"
#include "trajectory_data/quadrotor_20hz_y_axis_line.hpp"
#include "nn_inference.h"

extern "C" {

typedef Matrix<tinytype, NSTATES, 1> tiny_VectorNx;

int main() {
    // True plant disturbance fonksiyonu - quadrotor_tracking_nn_v2.cpp ile aynı
    auto true_dist = [](const tiny_VectorNx& x) {
        tiny_VectorNx d = tiny_VectorNx::Zero();
        const float g = 9.81f, dt = 0.05f, drag = 0.3f;
        d(8) = -g * 0.0909f * dt;
        d(6) = -drag * x(6) * dt;
        d(7) = -drag * x(7) * dt;
        d(8) += -drag * x(8) * dt;
        return d;
    };

    // Birkaç test velocity
    float test_vels[5][3] = {
        {0.0f, 0.0f, 0.0f},
        {0.1f, -0.2f, 0.05f},
        {0.3f, 0.3f, -0.3f},
        {-0.4f, 0.4f, 0.1f},
        {0.5f, 0.0f, 0.0f},
    };

    printf("Velocity         | TRUE residual (x,y,z)         | NN output (x,y,z)            | diff\n");
    printf("---------------------------------------------------------------------------------------------\n");
    for (int k = 0; k < 5; ++k) {
        tiny_VectorNx x = tiny_VectorNx::Zero();
        x(6) = test_vels[k][0];
        x(7) = test_vels[k][1];
        x(8) = test_vels[k][2];
        
        tiny_VectorNx td = true_dist(x);
        
        float nn_out[3];
        nn_inference(test_vels[k], nn_out);
        
        printf("(%+.2f,%+.2f,%+.2f) | (%+.5f, %+.5f, %+.5f) | (%+.5f, %+.5f, %+.5f) | dz=%+.5f\n",
               test_vels[k][0], test_vels[k][1], test_vels[k][2],
               td(6), td(7), td(8),
               nn_out[0], nn_out[1], nn_out[2],
               td(8) - nn_out[2]);
    }
    return 0;
}

}
