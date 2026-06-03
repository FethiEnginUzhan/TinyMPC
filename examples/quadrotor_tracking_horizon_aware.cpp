// Horizon-aware disturbance feedforward
// Her step için, gelecekteki state'leri tahmin et, her birinin disturbance'ını ayrı hesapla
// fdyn artık nx × N → horizon boyunca DEĞİŞKEN

#define NSTATES 12
#define NINPUTS 4
#define NHORIZON 10
#define NTOTAL 301

#include <iostream>
#include <cmath>
#include <tinympc/tiny_api.hpp>

#include "problem_data/quadrotor_20hz_params.hpp"
#include "trajectory_data/quadrotor_20hz_y_axis_line.hpp"

extern "C" {

typedef Matrix<tinytype, NINPUTS, NHORIZON-1> tiny_MatrixNuNhm1;
typedef Matrix<tinytype, NSTATES, NHORIZON> tiny_MatrixNxNh;
typedef Matrix<tinytype, NSTATES, 1> tiny_VectorNx;

// Aynı nonlinear disturbance (strong test ile aynı)
tiny_VectorNx strong_disturbance(const tiny_VectorNx& x) {
    tiny_VectorNx d = tiny_VectorNx::Zero();
    tinytype dx = x(6), dy = x(7), dz = x(8);
    tinytype roll = x(3), pitch = x(4);
    d(6) = -0.5 * std::abs(dx) * dx;
    d(7) = -0.5 * std::abs(dy) * dy;
    d(8) = -0.3 * std::abs(dz) * dz;
    d(6) += 0.2 * roll * dx;
    d(7) += 0.2 * pitch * dy;
    return d;
}

int main(int argc, char** argv)
{
    bool use_ff = (argc > 1);
    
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

    for (int k = 0; k < NTOTAL - NHORIZON; ++k)
    {
        tinytype err = (x0 - work->Xref.col(1)).norm();
        total_err += err;
        if (err > max_err) max_err = err;

        tiny_set_x0(solver, x0);
        work->Xref = Xref_total.block<NSTATES, NHORIZON>(0, k);
        
        // ⭐ HORIZON-AWARE FEEDFORWARD ⭐
        if (use_ff) {
            // Rolling prediction: x_pred[0] = x0, sonra Adyn*x_pred + Bdyn*u_warm
            // u_warm: önceki solve'dan gelen u (warm start)
            tiny_VectorNx x_pred = x0;
            for (int i = 0; i < NHORIZON; ++i) {
                // Disturbance for THIS predicted state
                work->fdyn.col(i) = strong_disturbance(x_pred);
                // Propagate to next stage (using current solution u as best guess)
                if (i < NHORIZON - 1) {
                    // warm start u, eğer yoksa zero
                    tinyVector u_i = (i < work->u.cols()) ? 
                        tinyVector(work->u.col(i)) : tinyVector::Zero(NINPUTS);
                    x_pred = Adyn * x_pred + Bdyn * u_i + work->fdyn.col(i);
                }
            }
        } else {
            work->fdyn = tiny_MatrixNxNh::Zero();
        }
        
        work->y = tiny_MatrixNuNhm1::Zero();
        work->g = tiny_MatrixNxNh::Zero();
        tiny_solve(solver);
        total_iter += solver->solution->iter;

        // Gerçek dynamics
        x0 = work->Adyn * x0 + work->Bdyn * work->u.col(0) + strong_disturbance(x0);
    }

    printf("Mode: %s | avg=%.4f | max=%.4f | iter=%d\n",
           use_ff ? "HORIZON-AWARE FF" : "vanilla (no FF)",
           total_err / (NTOTAL - NHORIZON), max_err, total_iter);
    return 0;
}

}
