#include "nscpu/heat1d.hpp"

#include "nscpu/tridiagonal.hpp"

#include <cstddef>
#include <stdexcept>

namespace nscpu {

double diffusion_number(double alpha, double dx, double dt) {
    return alpha * dt / (dx * dx);
}

namespace {

// Solve (1 + 2 theta r) u_i - theta r (u_{i-1} + u_{i+1}) = rhs_i for the
// interior nodes, with the boundary values of u kept fixed. theta = 1 gives
// BTCS, theta = 1/2 gives Crank-Nicolson.
void implicit_solve(std::vector<double> &u, const std::vector<double> &rhs,
                    double r, double theta) {
    const std::size_t n = u.size() - 2; // interior unknowns
    std::vector<double> a(n, -theta * r), b(n, 1.0 + 2.0 * theta * r),
        c(n, -theta * r), d(n);
    for (std::size_t m = 0; m < n; ++m) {
        d[m] = rhs[m + 1];
    }
    // The boundary values are known, so they move to the right-hand side.
    d[0] += theta * r * u.front();
    d[n - 1] += theta * r * u.back();
    const std::vector<double> x = solve_tridiagonal(a, b, c, d);
    for (std::size_t m = 0; m < n; ++m) {
        u[m + 1] = x[m];
    }
}

} // namespace

void heat1d_step(std::vector<double> &u, double alpha, double dx, double dt,
                 HeatScheme scheme) {
    if (u.size() < 3) {
        throw std::invalid_argument("heat1d_step: need at least 3 nodes");
    }
    const double r = diffusion_number(alpha, dx, dt);
    const std::size_t n = u.size();

    switch (scheme) {
    case HeatScheme::FTCS: {
        std::vector<double> next(u);
        for (std::size_t i = 1; i + 1 < n; ++i) {
            next[i] = u[i] + r * (u[i - 1] - 2.0 * u[i] + u[i + 1]);
        }
        u.swap(next);
        break;
    }
    case HeatScheme::BTCS: {
        implicit_solve(u, u, r, 1.0);
        break;
    }
    case HeatScheme::CrankNicolson: {
        // Right-hand side: the explicit half of the trapezoidal rule.
        std::vector<double> rhs(u);
        for (std::size_t i = 1; i + 1 < n; ++i) {
            rhs[i] = u[i] + 0.5 * r * (u[i - 1] - 2.0 * u[i] + u[i + 1]);
        }
        implicit_solve(u, rhs, r, 0.5);
        break;
    }
    }
}

void heat1d_run(std::vector<double> &u, double alpha, double dx, double dt,
                int steps, HeatScheme scheme) {
    for (int s = 0; s < steps; ++s) {
        heat1d_step(u, alpha, dx, dt, scheme);
    }
}

} // namespace nscpu
