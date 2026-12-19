#include "nscpu/config.hpp"
#include "nscpu/poisson.hpp"
#include "test.hpp"

using namespace nscpu;

namespace {

struct Problem {
    Field2D f, exact;
    double h;
    Boundary bc;
};

// Manufactured solutions on the unit square, all with lap(u) = -2 pi^2 u:
//   Dirichlet:     u = sin(pi x) sin(pi y) at cell centres
//   Neumann:       u = cos(pi x) cos(pi y) at cell centres (zero mean)
//   DirichletNode: u = sin(pi x) sin(pi y) at the interior nodes
Problem make_problem(int n, Boundary bc) {
    Problem p;
    p.bc = bc;
    const bool nodes = bc == Boundary::DirichletNode;
    p.h = 1.0 / n;
    const int m = nodes ? n - 1 : n;
    p.f = Field2D(m, m);
    p.exact = Field2D(m, m);
    for (int j = 0; j < m; ++j) {
        for (int i = 0; i < m; ++i) {
            const double x = nodes ? (i + 1) * p.h : (i + 0.5) * p.h;
            const double y = nodes ? (j + 1) * p.h : (j + 0.5) * p.h;
            const double u = bc == Boundary::Neumann
                                 ? std::cos(pi * x) * std::cos(pi * y)
                                 : std::sin(pi * x) * std::sin(pi * y);
            p.exact(i, j) = u;
            p.f(i, j) = -2.0 * pi * pi * u;
        }
    }
    return p;
}

// A smooth right-hand side that is not an eigenvector of the discrete
// Laplacian (so no solver can get lucky and finish in one step).
Field2D generic_rhs(int n) {
    Field2D f(n, n);
    const double h = 1.0 / n;
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i) {
            const double x = (i + 0.5) * h, y = (j + 0.5) * h;
            f(i, j) = std::exp(x) * (1.0 + y * y) + 4.0 * x * (1.0 - y);
        }
    }
    return f;
}

double max_error(const Field2D &u, const Field2D &exact) {
    double e = 0.0;
    for (std::size_t k = 0; k < u.size(); ++k) {
        e = std::max(e, std::abs(u.values()[k] - exact.values()[k]));
    }
    return e;
}

} // namespace

TEST_CASE("the discrete Laplacian is second-order accurate") {
    for (Boundary bc : {Boundary::Dirichlet, Boundary::Neumann}) {
        double errs[2];
        int idx = 0;
        for (int n : {32, 64}) {
            const Problem p = make_problem(n, bc);
            Field2D lu;
            apply_laplacian(p.exact, lu, p.h, bc);
            // Compare away from the boundary rows, where the cell-centred
            // ghost rule is only first order locally.
            double e = 0.0;
            for (int j = 2; j < n - 2; ++j) {
                for (int i = 2; i < n - 2; ++i) {
                    e = std::max(e, std::abs(lu(i, j) - p.f(i, j)));
                }
            }
            errs[idx++] = e;
        }
        CHECK_NEAR(observed_order(errs[0], errs[1]), 2.0, 0.1);
    }
}

TEST_CASE("every solver reaches the tolerance on every boundary type") {
    for (PoissonSolver s :
         {PoissonSolver::Jacobi, PoissonSolver::GaussSeidel,
          PoissonSolver::SOR, PoissonSolver::CG, PoissonSolver::Multigrid}) {
        for (Boundary bc :
             {Boundary::Dirichlet, Boundary::Neumann, Boundary::DirichletNode}) {
            if (s == PoissonSolver::Multigrid && bc == Boundary::DirichletNode) {
                continue;
            }
            const Problem p = make_problem(16, bc);
            Field2D u(p.f.nx(), p.f.ny());
            PoissonOptions opt;
            opt.tolerance = 1e-9;
            opt.max_iterations = 50000;
            if (bc == Boundary::Neumann) {
                opt.jacobi_weight = 0.8; // see the next test
            }
            const SolveStats st = solve_poisson(s, u, p.f, p.h, bc, opt);
            CHECK(st.converged);
            CHECK_LT(relative_residual(u, p.f, p.h, bc), 1e-8);
        }
    }
}

TEST_CASE("plain Jacobi stalls on the pure Neumann problem") {
    // The checkerboard mode flips sign every sweep instead of decaying.
    const Problem p = make_problem(16, Boundary::Neumann);
    Field2D u(16, 16);
    PoissonOptions opt;
    opt.tolerance = 1e-9;
    opt.max_iterations = 5000;
    const SolveStats plain = solve_jacobi(u, p.f, p.h, Boundary::Neumann, opt);
    CHECK(!plain.converged);
    CHECK_LT(1e-4, plain.residual);
    Field2D w(16, 16);
    opt.jacobi_weight = 0.8;
    const SolveStats weighted = solve_jacobi(w, p.f, p.h, Boundary::Neumann, opt);
    CHECK(weighted.converged);
}

TEST_CASE("sin(pi x) sin(pi y) is an eigenvector: CG finishes in one step") {
    const Problem p = make_problem(32, Boundary::Dirichlet);
    Field2D u(32, 32);
    PoissonOptions opt;
    opt.tolerance = 1e-12;
    CHECK(solve_cg(u, p.f, p.h, Boundary::Dirichlet, opt).iterations == 1);
}

TEST_CASE("solutions converge to the exact answer at second order") {
    for (Boundary bc :
         {Boundary::Dirichlet, Boundary::Neumann, Boundary::DirichletNode}) {
        double errs[2];
        int idx = 0;
        for (int n : {32, 64}) {
            const Problem p = make_problem(n, bc);
            Field2D u(p.f.nx(), p.f.ny());
            PoissonOptions opt;
            opt.tolerance = 1e-12;
            solve_cg(u, p.f, p.h, bc, opt);
            errs[idx++] = max_error(u, p.exact);
        }
        CHECK_NEAR(observed_order(errs[0], errs[1]), 2.0, 0.1);
    }
}

TEST_CASE("multigrid needs about the same number of cycles on any grid") {
    int cycles[2];
    int idx = 0;
    for (int n : {32, 256}) {
        const Field2D f = generic_rhs(n);
        Field2D u(n, n);
        PoissonOptions opt;
        opt.tolerance = 1e-10;
        const SolveStats st = solve_multigrid(u, f, 1.0 / n,
                                              Boundary::Dirichlet, opt);
        CHECK(st.converged);
        cycles[idx++] = st.iterations;
    }
    CHECK(cycles[0] <= 15);
    CHECK(cycles[1] <= cycles[0] + 3);
}

TEST_CASE("iteration counts: Jacobi > Gauss-Seidel > SOR > CG > multigrid") {
    const Field2D f = generic_rhs(32);
    PoissonOptions opt;
    opt.tolerance = 1e-6;
    opt.max_iterations = 100000;
    int it[5];
    int idx = 0;
    for (PoissonSolver s :
         {PoissonSolver::Jacobi, PoissonSolver::GaussSeidel, PoissonSolver::SOR,
          PoissonSolver::CG, PoissonSolver::Multigrid}) {
        Field2D u(32, 32);
        it[idx++] =
            solve_poisson(s, u, f, 1.0 / 32, Boundary::Dirichlet, opt).iterations;
    }
    // Gauss-Seidel needs about half the sweeps of Jacobi (sweeps are checked
    // in blocks of 10, hence the slack).
    CHECK_NEAR(static_cast<double>(it[1]) / it[0], 0.5, 0.05);
    CHECK_LT(it[2] * 5, it[1]); // optimal SOR: O(n) instead of O(n^2)
    CHECK_LT(it[3], it[2]);
    CHECK_LT(it[4], 12); // a handful of V-cycles
}

TEST_CASE("Neumann solves return the zero-mean solution") {
    const Problem p = make_problem(16, Boundary::Neumann);
    Field2D u(16, 16, 5.0); // start far from zero mean
    Field2D f = p.f;
    for (double &x : f.values()) {
        x += 3.0; // incompatible part: removed by the solver
    }
    solve_cg(u, f, p.h, Boundary::Neumann);
    CHECK_NEAR(sum(u.values()), 0.0, 1e-9);
    CHECK_LT(max_error(u, p.exact), 0.01);
}

TEST_CASE("optimal SOR factor") {
    CHECK_NEAR(optimal_sor_omega(32, 32), 2.0 / (1.0 + std::sin(pi / 32)), 0.0);
    CHECK_LT(1.8, optimal_sor_omega(32, 32));
}
