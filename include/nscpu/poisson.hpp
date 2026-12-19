#pragma once

#include "nscpu/field.hpp"

namespace nscpu {

// Iterative solvers for the 2D Poisson equation  lap(u) = f  discretized with
// the 5-point stencil
//
//     (u[i-1,j] + u[i+1,j] + u[i,j-1] + u[i,j+1] - 4 u[i,j]) / h^2 = f[i,j]
//
// on an nx-by-ny grid of spacing h. Every projection method for Navier-Stokes
// spends most of its time here, so this is where solver choice matters most.
//
// Boundaries are handled with a ghost value one cell outside the grid:
//   Dirichlet     cell-centred grid, u = 0 on the wall halfway between the
//                 last cell and the ghost:      ghost = -u[edge]
//   Neumann       cell-centred grid, du/dn = 0: ghost = +u[edge]
//                 (the solution is only defined up to a constant; the solvers
//                 return the zero-mean one, and remove the mean of f first)
//   DirichletNode node grid where the boundary nodes themselves hold u = 0
//                 and only interior nodes are unknowns: ghost = 0
enum class Boundary { Dirichlet, Neumann, DirichletNode };

enum class PoissonSolver { Jacobi, GaussSeidel, SOR, CG, Multigrid };

struct PoissonOptions {
    int max_iterations = 20000;
    // Stop when rms(f - lap(u)) <= tolerance * rms(f).
    double tolerance = 1e-8;
    // SOR relaxation factor; 0 means "use the optimal one for this grid".
    double omega = 0.0;
    // Weighted Jacobi: u <- u + w (u_jacobi - u). Plain Jacobi (w = 1) never
    // converges on the pure Neumann problem: the checkerboard mode has
    // iteration eigenvalue -1 there. Any 0 < w < 1 fixes it.
    double jacobi_weight = 1.0;
    // Multigrid smoothing sweeps before and after the coarse correction.
    int pre_smooth = 2;
    int post_smooth = 2;
};

struct SolveStats {
    int iterations = 0;    // sweeps, CG iterations or V-cycles
    double residual = 0.0; // final relative residual
    bool converged = false;
};

// out = lap(u) with the boundary rule above.
void apply_laplacian(const Field2D &u, Field2D &out, double h, Boundary bc);

// rms(f - lap(u)) / rms(f)  (or the absolute rms if f is zero).
double relative_residual(const Field2D &u, const Field2D &f, double h,
                         Boundary bc);

// Subtract the mean value (used for the Neumann problem).
void remove_mean(Field2D &u);

// 2 / (1 + sin(pi / n)), the optimal SOR factor for the model problem.
double optimal_sor_omega(int nx, int ny);

// Each solver uses u as the initial guess and overwrites it with the answer.
SolveStats solve_jacobi(Field2D &u, const Field2D &f, double h, Boundary bc,
                        const PoissonOptions &opt = {});
SolveStats solve_gauss_seidel(Field2D &u, const Field2D &f, double h,
                              Boundary bc, const PoissonOptions &opt = {});
SolveStats solve_sor(Field2D &u, const Field2D &f, double h, Boundary bc,
                     const PoissonOptions &opt = {});
SolveStats solve_cg(Field2D &u, const Field2D &f, double h, Boundary bc,
                    const PoissonOptions &opt = {});
// Geometric multigrid V-cycles. Needs Dirichlet or Neumann and nx, ny
// divisible by 2 at least once (powers of two work best).
SolveStats solve_multigrid(Field2D &u, const Field2D &f, double h, Boundary bc,
                           const PoissonOptions &opt = {});

SolveStats solve_poisson(PoissonSolver solver, Field2D &u, const Field2D &f,
                         double h, Boundary bc,
                         const PoissonOptions &opt = {});

const char *to_string(PoissonSolver solver);

} // namespace nscpu
