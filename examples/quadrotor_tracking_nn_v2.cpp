// quadrotor_tracking_nn_v2.cpp
// DOĞRU kurgu: Gerçek plant ≠ NN-knowing plant
//
// - Nominal plant (MPC içinde): Adyn, Bdyn (m_nom varsayar)
// - GERÇEK plant: Adyn, Bdyn + m_real_bias (z-axis gravity ek + lateral drag)
// - NN: bu bias'ı öğrenmiş, feedforward ile yardım eder

#define NSTATES 12
#define NINPUTS 4
#define NHORIZON 10
#define NTOTAL 301

#include <iostream>
#include <cstring>
#include <cmath>
#include <tinympc/tiny_api.hpp>

#include "problem_data/quadrotor_20hz_params.hpp"
#include "trajectory_data/quadrotor_20hz_y_axis_line.hpp"
#include "nn_inference.h"

extern "C" {

typedef Matrix<tinytype, NINPUTS, NHORIZON-1> tiny_MatrixNuNhm1;
typedef Matrix<tinytype, NSTATES, NHORIZON> tiny_MatrixNxNh;
typedef Matrix<tinytype, NSTATES, 1> tiny_VectorNx;

// GERÇEK plant disturbance — collect_data.py senaryosu:
// %10 fazla kütle → z'de sabit ek aşağı kuvvet
// drag → her velocity bileşenine -k*v
// Bu, NN'in öğrenmesi gereken şey
tiny_VectorNx true_plant_residual(const tiny_VectorNx& x) {
    tiny_VectorNx d = tiny_VectorNx::Zero();
    const float m_nom = 0.027f;
    const float g = 9.81f;
    const float drag = 0.01f;
    
    // %10 ekstra kütle: z'de ek aşağı acceleration
    // dt=0.05 ile entegre edilmiş velocity bias
    const float dt = 0.05f;
    d(8) = -0.1f * g * dt;  // ≈ -0.049 m/s per step in dz
    
    // Drag (her velocity bileşenine)
    d(6) = -drag * x(6) * dt;
    d(7) = -drag * x(7) * dt;
    d(8) += -drag * x(8) * dt;
    
    return d;
}

// NN-based feedforward — NN'in öğrendiği residual'a dayanır
tiny_VectorNx nn_feedforward(const tiny_VectorNx& x) {
    tiny_VectorNx d = tiny_VectorNx::Zero();
    float vel[3] = { (float)x(6), (float)x(7), (float)x(8) };
    float out[3];
    nn_inference(vel, out);
    // NN output is force (Newton); convert to velocity bias: F*dt/m_nom
    const float m_nom = 0.027f;
    const float dt = 0.05f;
    const float scale = dt / m_nom;
    d(6) = (tinytype)(out[0] * scale);
    d(7) = (tinytype)(out[1] * scale);
    d(8) = (tinytype)(out[2] * scale);
    return d;
}

int main(int argc, char** argv) {
    int mode = (argc > 1) ? std::atoi(argv[1]) : 0;
    const char* mode_name = (mode == 0) ? "VANILLA-MPC (no NN)" : "NN-MPC (FF)";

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

    tinytype total_err = 0, max_err = 0;
    tinytype total_z_err = 0;
    int total_iter = 0;

    for (int k = 0; k < NTOTAL - NHORIZON; ++k) {
        tinytype err = (x0 - work->Xref.col(1)).norm();
        total_err += err;
        if (err > max_err) max_err = err;
        total_z_err += std::abs(x0(2) - work->Xref.col(1)(2));

        tiny_set_x0(solver, x0);
        work->Xref = Xref_total.block<NSTATES, NHORIZON>(0, k);

        // === NN feedforward (only in NN-MPC mode) ===
        if (mode == 1) {
            tiny_VectorNx d = nn_feedforward(x0);
            work->fdyn = d.replicate<1, NHORIZON>();
        } else {
            work->fdyn = tiny_MatrixNxNh::Zero();
        }

        work->y = tiny_MatrixNuNhm1::Zero();
        work->g = tiny_MatrixNxNh::Zero();
        tiny_solve(solver);
        total_iter += solver->solution->iter;

        // GERÇEK dynamics: nominal + true plant residual (NN'den BAĞIMSIZ)
        x0 = work->Adyn * x0 + work->Bdyn * work->u.col(0) + true_plant_residual(x0);
    }

    printf("Mode: %-25s | tot_err=%.4f | max=%.4f | z_err=%.4f | iter=%d\n",
           mode_name,
           total_err / (NTOTAL - NHORIZON),
           max_err,
           total_z_err / (NTOTAL - NHORIZON),
           total_iter);
    return 0;
}

}
