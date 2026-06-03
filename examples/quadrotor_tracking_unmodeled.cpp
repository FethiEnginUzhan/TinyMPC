// Disturbance VAR ama MPC bilmiyor (fdyn = 0)
// NN olmayan vanilla MPC + gerçek disturbance = bizim baseline

#define NSTATES 12
#define NINPUTS 4
#define NHORIZON 10
#define NTOTAL 301

#include <iostream>
#include <tinympc/tiny_api.hpp>

#include "problem_data/quadrotor_20hz_params.hpp"
#include "trajectory_data/quadrotor_20hz_y_axis_line.hpp"

extern "C" {

typedef Matrix<tinytype, NINPUTS, NHORIZON-1> tiny_MatrixNuNhm1;
typedef Matrix<tinytype, NSTATES, NHORIZON> tiny_MatrixNxNh;
typedef Matrix<tinytype, NSTATES, 1> tiny_VectorNx;

tiny_VectorNx synthetic_disturbance(const tiny_VectorNx& x) {
    tiny_VectorNx d = tiny_VectorNx::Zero();
    d(6) = -0.01 * x(0);
    d(7) = -0.01 * x(1);
    d(8) = -0.005 * x(2);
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

    tinytype total_err = 0;
    tinytype max_err = 0;

    for (int k = 0; k < NTOTAL - NHORIZON; ++k)
    {
        tinytype err = (x0 - work->Xref.col(1)).norm();
        total_err += err;
        if (err > max_err) max_err = err;

        tiny_set_x0(solver, x0);
        work->Xref = Xref_total.block<NSTATES, NHORIZON>(0, k);
        
        /* fdyn = 0 — MPC disturbance'tan habersiz */
        work->fdyn = Matrix<tinytype, NSTATES, NHORIZON>::Zero();
        
        work->y = tiny_MatrixNuNhm1::Zero();
        work->g = tiny_MatrixNxNh::Zero();
        tiny_solve(solver);

        /* Ama gerçek dynamics'te disturbance VAR */
        x0 = work->Adyn * x0 + work->Bdyn * work->u.col(0) + synthetic_disturbance(x0);
    }

    printf("=== Unmodeled disturbance (no NN) ===\n");
    printf("Average tracking error: %.4f\n", total_err / (NTOTAL - NHORIZON));
    printf("Max tracking error: %.4f\n", max_err);
    return 0;
}

}
