// quadrotor_tracking_nn.cpp
// Gerçek NN modeli + TinyMPC entegrasyonu
//
// NN: trained_model_v_small (3->16->16->3, 387 params)
// Input:  velocity [vx, vy, vz] (state indices 6,7,8)
// Output: residual force correction
//
// Strateji: NN output -> work->fdyn (per-stage, naive replicated VEYA horizon-aware)
// Karşılaştırma: vanilla MPC vs NN-MPC

#define NSTATES 12
#define NINPUTS 4
#define NHORIZON 10
#define NTOTAL 301

#include <iostream>
#include <cstring>
#include <tinympc/tiny_api.hpp>

#include "problem_data/quadrotor_20hz_params.hpp"
#include "trajectory_data/quadrotor_20hz_y_axis_line.hpp"
#include "nn_inference.h"

extern "C" {

typedef Matrix<tinytype, NINPUTS, NHORIZON-1> tiny_MatrixNuNhm1;
typedef Matrix<tinytype, NSTATES, NHORIZON> tiny_MatrixNxNh;
typedef Matrix<tinytype, NSTATES, 1> tiny_VectorNx;

// NN'i state'ten çağıran wrapper: 12-d state -> 12-d fdyn
// Sadece velocity bileşenlerine (index 6,7,8) NN katkısı ekleniyor
tiny_VectorNx nn_residual_from_state(const tiny_VectorNx& x) {
    tiny_VectorNx d = tiny_VectorNx::Zero();
    
    // Extract velocity (state index 6,7,8 = vx,vy,vz)
    float vel[3] = { (float)x(6), (float)x(7), (float)x(8) };
    float out[3];
    
    nn_inference(vel, out);
    
    // NN output = velocity dynamics residual
    d(6) = (tinytype)out[0];
    d(7) = (tinytype)out[1];
    d(8) = (tinytype)out[2];
    
    return d;
}

int main(int argc, char** argv) {
    // Mode: 0 = vanilla MPC (no NN), 1 = NN feedforward (naive replicated)
    int mode = (argc > 1) ? std::atoi(argv[1]) : 0;
    const char* mode_name = (mode == 0) ? "VANILLA-MPC" : "NN-MPC (naive FF)";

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
               rho_value, NSTATES, NINPUTS, NHORIZON, 0); // verbose = 0
    tiny_set_bound_constraints(solver, x_min, x_max, u_min, u_max);
    solver->settings->max_iter = 100;
    TinyWorkspace *work = solver->work;

    Matrix<tinytype, NSTATES, NTOTAL> Xref_total = 
        Eigen::Map<Matrix<tinytype, NSTATES, NTOTAL>>(Xref_data);
    work->Xref = Xref_total.block<NSTATES, NHORIZON>(0, 0);
    tiny_VectorNx x0 = work->Xref.col(0);

    tinytype total_err = 0, max_err = 0;
    int total_iter = 0;

    for (int k = 0; k < NTOTAL - NHORIZON; ++k) {
        tinytype err = (x0 - work->Xref.col(1)).norm();
        total_err += err;
        if (err > max_err) max_err = err;

        tiny_set_x0(solver, x0);
        work->Xref = Xref_total.block<NSTATES, NHORIZON>(0, k);

        // === NN feedforward ===
        if (mode == 1) {
            // Naive: NN tahmini horizon boyunca aynı kopyalanıyor
            tiny_VectorNx d = nn_residual_from_state(x0);
            work->fdyn = d.replicate<1, NHORIZON>();
        } else {
            work->fdyn = tiny_MatrixNxNh::Zero();
        }

        work->y = tiny_MatrixNuNhm1::Zero();
        work->g = tiny_MatrixNxNh::Zero();
        tiny_solve(solver);
        total_iter += solver->solution->iter;

        // GERÇEK dynamics — NN her zaman uygulanır (real plant)
        tiny_VectorNx true_residual = nn_residual_from_state(x0);
        x0 = work->Adyn * x0 + work->Bdyn * work->u.col(0) + true_residual;
    }

    printf("Mode: %-25s | avg=%.4f | max=%.4f | iter=%d\n",
           mode_name, total_err / (NTOTAL - NHORIZON), max_err, total_iter);
    return 0;
}

}
