// Compare the Poisson solvers on the model problem lap(u) = f, Dirichlet,
// for several grid sizes: iterations, time, and the final error.
//
// The exact solution is u = sin(pi x) sin(pi y) exp(x + y). (Plain
// sin(pi x) sin(pi y) would be an eigenvector of the discrete Laplacian, and
// CG would solve it in a single iteration, which says nothing.)
//
//     ./solvers_bench sizes=32,64,128,256 tol=1e-8
#include "args.hpp"
#include "nscpu/nscpu.hpp"

#include <cstdio>
#include <sstream>
#include <vector>

using namespace nscpu;

int main(int argc, char **argv) {
    const Args args(argc, argv);
    const double tol = args.get("tol", 1e-8);
    std::vector<int> sizes;
    {
        std::stringstream ss(args.get("sizes", std::string("32,64,128,256")));
        std::string item;
        while (std::getline(ss, item, ',')) {
            sizes.push_back(std::stoi(item));
        }
    }
    std::printf("threads = %d, tolerance = %.0e\n\n", max_threads(), tol);
    std::printf("%6s  %-12s %10s %10s %12s\n", "n", "solver", "iters", "time(s)",
                "max error");
    for (int n : sizes) {
        const double h = 1.0 / n;
        Field2D f(n, n), exact(n, n);
        for (int j = 0; j < n; ++j) {
            for (int i = 0; i < n; ++i) {
                const double x = (i + 0.5) * h, y = (j + 0.5) * h;
                const double sx = std::sin(pi * x), sy = std::sin(pi * y);
                const double cx = std::cos(pi * x), cy = std::cos(pi * y);
                const double e = std::exp(x + y);
                exact(i, j) = sx * sy * e;
                f(i, j) = e * (2.0 * (1.0 - pi * pi) * sx * sy +
                               2.0 * pi * (cx * sy + sx * cy));
            }
        }
        for (PoissonSolver s :
             {PoissonSolver::Jacobi, PoissonSolver::GaussSeidel,
              PoissonSolver::SOR, PoissonSolver::CG, PoissonSolver::Multigrid}) {
            // Jacobi and Gauss-Seidel need O(n^2) sweeps: skip big grids.
            if ((s == PoissonSolver::Jacobi || s == PoissonSolver::GaussSeidel) &&
                n > 128) {
                continue;
            }
            Field2D u(n, n);
            PoissonOptions opt;
            opt.tolerance = tol;
            opt.max_iterations = 1000000;
            Timer t;
            const SolveStats st = solve_poisson(s, u, f, h, Boundary::Dirichlet, opt);
            const double secs = t.seconds();
            double err = 0.0;
            for (std::size_t k = 0; k < u.size(); ++k) {
                err = std::max(err, std::abs(u.values()[k] - exact.values()[k]));
            }
            std::printf("%6d  %-12s %10d %10.4f %12.3e%s\n", n, to_string(s),
                        st.iterations, secs, err, st.converged ? "" : "  (!)");
        }
        std::printf("\n");
    }
    return 0;
}
