// Test: time-varying fdyn (disturbance feedforward)
// NN integration için template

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

// Yapay disturbance — NN'in yerini tutar (test için)
// State-dependent: x_dot disturbance = -0.1 * x_position
tiny_VectorNx synthetic_disturbance(const tiny_VectorNx& x) {
    tiny_VectorNx d = tiny_VectorNx::Zero();
    // Sadece linear velocity'lere küçük disturbance ekle
    d(6) = -0.01 * x(0);   // dx -= 0.01 * x
    d(7) = -0.01 * x(1);   // dy -= 0.01 * y
    d(8) = -0.005 * x(2);  // dz -= 0.005 * z
    return d;
}

int main()
{
    TinySolver *solver;
    tinyMatrix Adyn = Map<Matrix<tinytype, NSTATES, NSTATES, RowMajor>>(Adyn_data);
    tinyMatrix Bdyn = Map<Matrix<tinytype, NSTATES, NINPUTS, RowMajor>>(Bdyn_data);
    tinyMatrix fdyn = Matrix<tinytype, NSTATES, NHORIZON>::Zero();
    tinyVector Q = Map<Matrix<tinytype, NSTATES, 1>>(Q_data);
    tinyVector R = Map<Matrix<tinytype, NINPUTS, 1>>(R_data);

    tinyMatrix x_min = tiny_MatrixNxNh::Constant(-5);
    tinyMatrix x_max = tiny_MatrixNxNh::Constant(5);
    tinyMatrix u_min = tiny_MatrixNuNhm1::Constant(-0.5);
    tinyMatrix u_max = tiny_MatrixNuNhm1::Constant(0.5);

    tiny_setup(&solver, Adyn, Bdyn, fdyn, Q.asDiagonal(), R.asDiagonal(),
               rho_value, NSTATES, NINPUTS, NHORIZON, 1);
    tiny_set_bound_constraints(solver, x_min, x_max, u_min, u_max);
    solver->settings->max_iter = 100;
    TinyWorkspace *work = solver->work;

    Matrix<tinytype, NSTATES, NTOTAL> Xref_total = 
        Eigen::Map<Matrix<tinytype, NSTATES, NTOTAL>>(Xref_data);
    work->Xref = Xref_total.block<NSTATES, NHORIZON>(0, 0);
    tiny_VectorNx x0 = work->Xref.col(0);

    int total_iter = 0;
    tinytype total_err = 0;
    tinytype max_err = 0;

    for (int k = 0; k < NTOTAL - NHORIZON; ++k)
    {
        // Tracking error
        tinytype err = (x0 - work->Xref.col(1)).norm();
        total_err += err;
        if (err > max_err) max_err = err;

        // 1. Update measurement
        tiny_set_x0(solver, x0);

        // 2. Reference update (kayan pencere)
        work->Xref = Xref_total.block<NSTATES, NHORIZON>(0, k);

        // 3. ⭐ FDYN UPDATE — disturbance feedforward
        // Burası NN'in yerine geçer
        work->fdyn = synthetic_disturbance(x0).replicate<1, NHORIZON>(); // naive: horizon-constant

        // 4. Reset dual
        work->y = tiny_MatrixNuNhm1::Zero();
        work->g = tiny_MatrixNxNh::Zero();

        // 5. Solve
        tiny_solve(solver);
        total_iter += solver->solution->iter;

        // 6. Simulate GERÇEK dynamics (nominal + disturbance)
        x0 = work->Adyn * x0 + work->Bdyn * work->u.col(0) + synthetic_disturbance(x0);
    }

    printf("=== Time-varying fdyn test sonucu ===\n");
    printf("Total iterations: %d\n", total_iter);
    printf("Average tracking error: %.4f\n", total_err / (NTOTAL - NHORIZON));
    printf("Max tracking error: %.4f\n", max_err);
    return 0;
}

}
