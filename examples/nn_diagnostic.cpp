// Diagnostic: NN ne döndürüyor, true_plant_residual ne döndürüyor — eşleşiyor mu?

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

typedef Matrix<tinytype, NINPUTS, NHORIZON-1> tiny_MatrixNuNhm1;
typedef Matrix<tinytype, NSTATES, NHORIZON> tiny_MatrixNxNh;
typedef Matrix<tinytype, NSTATES, 1> tiny_VectorNx;

int main() {
    TinySolver *solver;
    tinyMatrix Adyn = Map<Matrix<tinytype, NSTATES, NSTATES, RowMajor>>(Adyn_data);
    tinyMatrix Bdyn = Map<Matrix<tinytype, NSTATES, NINPUTS, RowMajor>>(Bdyn_data);
    tinyMatrix fdyn = tiny_MatrixNxNh::Zero();
    tinyVector Q = Map<Matrix<tinytype, NSTATES, 1>>(Q_data);
    tinyVector R = Map<Matrix<tinytype, NINPUTS, 1>>(R_data);
    tinyMatrix x_min = tiny_MatrixNxNh::Constant(-5);
    tinyMatrix x_max = tiny_MatrixNxNh::Constant(5);
    tinyMatrix u_min = tiny_MatrixNuNhm1::Constant(-0.5);
    tinyMatrix u_max = tiny_MatrixNuNhm1::Constant(0.5);
    tiny_setup(&solver, Adyn, Bdyn, fdyn, Q.asDiagonal(), R.asDiagonal(),
               rho_value, NSTATES, NINPUTS, NHORIZON, 0);
    tiny_set_bound_constraints(solver, x_min, x_max, u_min, u_max);
    solver->settings->max_iter = 100;
    TinyWorkspace *work = solver->work;

    Matrix<tinytype, NSTATES, NTOTAL> Xref_total = 
        Eigen::Map<Matrix<tinytype, NSTATES, NTOTAL>>(Xref_data);
    work->Xref = Xref_total.block<NSTATES, NHORIZON>(0, 0);
    tiny_VectorNx x0 = work->Xref.col(0);

    printf("step | velocity(vx,vy,vz)      | true_disturbance         | NN_output\n");
    printf("-----|-------------------------|--------------------------|----------\n");

    for (int k = 0; k < 30; ++k) {
        tiny_set_x0(solver, x0);
        work->Xref = Xref_total.block<NSTATES, NHORIZON>(0, k);
        work->fdyn = tiny_MatrixNxNh::Zero();
        work->y = tiny_MatrixNuNhm1::Zero();
        work->g = tiny_MatrixNxNh::Zero();
        tiny_solve(solver);

        // Şu anki velocity'yi gör
        float vel[3] = {(float)x0(6), (float)x0(7), (float)x0(8)};
        float nn_out[3];
        nn_inference(vel, nn_out);

        // True disturbance
        const float dt = 0.05f, g = 9.81f, drag = 0.01f;
        float true_d[3];
        true_d[0] = -drag * x0(6) * dt;
        true_d[1] = -drag * x0(7) * dt;
        true_d[2] = -0.1f * g * dt - drag * x0(8) * dt;

        if (k < 30 && k % 3 == 0) {
            printf("%4d | (%+.3f, %+.3f, %+.3f) | (%+.4f, %+.4f, %+.4f) | (%+.4f, %+.4f, %+.4f)\n",
                k, vel[0], vel[1], vel[2],
                true_d[0], true_d[1], true_d[2],
                nn_out[0], nn_out[1], nn_out[2]);
        }

        // Forward (NN-free vanilla)
        x0 = work->Adyn * x0 + work->Bdyn * work->u.col(0);
        x0(8) -= 0.1f * g * dt;
        x0(6) -= drag * x0(6) * dt;
        x0(7) -= drag * x0(7) * dt;
        x0(8) -= drag * x0(8) * dt;
    }

    return 0;
}

}
