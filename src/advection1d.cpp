#include "nscpu/advection1d.hpp"

#include <cstddef>
#include <stdexcept>

namespace nscpu {

double courant_number(double a, double dx, double dt) { return a * dt / dx; }

namespace {

// Periodic index.
inline std::size_t wrap(long i, std::size_t n) {
    const long m = static_cast<long>(n);
    return static_cast<std::size_t>(((i % m) + m) % m);
}

// The finite-volume right-hand side  L(u)_i = -(F_{i+1/2} - F_{i-1/2}) / dx
// with MUSCL reconstruction and the exact upwind flux for linear advection.
std::vector<double> muscl_rhs(const std::vector<double> &u, double a,
                              double dx, Limiter limiter) {
    const std::size_t n = u.size();
    std::vector<double> slope(n), flux(n), rhs(n);
    for (std::size_t i = 0; i < n; ++i) {
        const double back = u[i] - u[wrap(static_cast<long>(i) - 1, n)];
        const double fwd = u[wrap(static_cast<long>(i) + 1, n)] - u[i];
        slope[i] = limited_slope(limiter, back, fwd);
    }
    // flux[i] is the flux through the face between cell i and cell i + 1.
    for (std::size_t i = 0; i < n; ++i) {
        const std::size_t ip = wrap(static_cast<long>(i) + 1, n);
        const double left = u[i] + 0.5 * slope[i];    // value just left
        const double right = u[ip] - 0.5 * slope[ip]; // value just right
        flux[i] = a >= 0.0 ? a * left : a * right;
    }
    for (std::size_t i = 0; i < n; ++i) {
        rhs[i] = -(flux[i] - flux[wrap(static_cast<long>(i) - 1, n)]) / dx;
    }
    return rhs;
}

} // namespace

void advection1d_step(std::vector<double> &u, double a, double dx, double dt,
                      AdvectionScheme scheme, Limiter limiter) {
    const std::size_t n = u.size();
    if (n < 3) {
        throw std::invalid_argument("advection1d_step: need at least 3 cells");
    }
    const double c = courant_number(a, dx, dt);
    std::vector<double> next(n);

    switch (scheme) {
    case AdvectionScheme::Upwind:
        for (std::size_t i = 0; i < n; ++i) {
            const double um = u[wrap(static_cast<long>(i) - 1, n)];
            const double up = u[wrap(static_cast<long>(i) + 1, n)];
            next[i] = c >= 0.0 ? u[i] - c * (u[i] - um)
                               : u[i] - c * (up - u[i]);
        }
        break;
    case AdvectionScheme::LaxFriedrichs:
        for (std::size_t i = 0; i < n; ++i) {
            const double um = u[wrap(static_cast<long>(i) - 1, n)];
            const double up = u[wrap(static_cast<long>(i) + 1, n)];
            next[i] = 0.5 * (up + um) - 0.5 * c * (up - um);
        }
        break;
    case AdvectionScheme::LaxWendroff:
        for (std::size_t i = 0; i < n; ++i) {
            const double um = u[wrap(static_cast<long>(i) - 1, n)];
            const double up = u[wrap(static_cast<long>(i) + 1, n)];
            next[i] = u[i] - 0.5 * c * (up - um) +
                      0.5 * c * c * (up - 2.0 * u[i] + um);
        }
        break;
    case AdvectionScheme::MUSCL: {
        // Strong-stability-preserving RK3 (Shu-Osher): three forward Euler
        // stages blended so that, if one Euler step is TVD, so is the whole
        // step.
        const std::vector<double> l0 = muscl_rhs(u, a, dx, limiter);
        std::vector<double> u1(n), u2(n);
        for (std::size_t i = 0; i < n; ++i) {
            u1[i] = u[i] + dt * l0[i];
        }
        const std::vector<double> l1 = muscl_rhs(u1, a, dx, limiter);
        for (std::size_t i = 0; i < n; ++i) {
            u2[i] = 0.75 * u[i] + 0.25 * (u1[i] + dt * l1[i]);
        }
        const std::vector<double> l2 = muscl_rhs(u2, a, dx, limiter);
        for (std::size_t i = 0; i < n; ++i) {
            next[i] = u[i] / 3.0 + 2.0 / 3.0 * (u2[i] + dt * l2[i]);
        }
        break;
    }
    }
    u.swap(next);
}

void advection1d_run(std::vector<double> &u, double a, double dx, double dt,
                     int steps, AdvectionScheme scheme, Limiter limiter) {
    for (int s = 0; s < steps; ++s) {
        advection1d_step(u, a, dx, dt, scheme, limiter);
    }
}

} // namespace nscpu
