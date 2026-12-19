#include "nscpu/burgers1d.hpp"

#include "nscpu/field.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>

namespace nscpu {

namespace {

inline double f(double u) { return 0.5 * u * u; }

inline std::size_t wrap(long i, std::size_t n) {
    const long m = static_cast<long>(n);
    return static_cast<std::size_t>(((i % m) + m) % m);
}

std::vector<double> rhs(const std::vector<double> &u, double dx,
                        BurgersFlux flux, Limiter limiter) {
    const std::size_t n = u.size();
    std::vector<double> slope(n, 0.0), face(n), out(n);
    if (limiter != Limiter::None) {
        for (std::size_t i = 0; i < n; ++i) {
            slope[i] =
                limited_slope(limiter, u[i] - u[wrap(long(i) - 1, n)],
                              u[wrap(long(i) + 1, n)] - u[i]);
        }
    }
    for (std::size_t i = 0; i < n; ++i) {
        const std::size_t ip = wrap(long(i) + 1, n);
        const double left = u[i] + 0.5 * slope[i];
        const double right = u[ip] - 0.5 * slope[ip];
        face[i] = flux == BurgersFlux::Godunov
                      ? godunov_flux_burgers(left, right)
                      : rusanov_flux_burgers(left, right);
    }
    for (std::size_t i = 0; i < n; ++i) {
        out[i] = -(face[i] - face[wrap(long(i) - 1, n)]) / dx;
    }
    return out;
}

} // namespace

double godunov_flux_burgers(double left, double right) {
    if (left <= right) {
        // Rarefaction fan. If it straddles u = 0 (a "transonic" fan), the
        // state sitting on the face is u = 0, whose flux is 0.
        if (left > 0.0) {
            return f(left);
        }
        if (right < 0.0) {
            return f(right);
        }
        return 0.0;
    }
    // Shock moving at the Rankine-Hugoniot speed s = (left + right) / 2.
    const double s = 0.5 * (left + right);
    return s > 0.0 ? f(left) : f(right);
}

double rusanov_flux_burgers(double left, double right) {
    const double speed = std::max(std::abs(left), std::abs(right));
    return 0.5 * (f(left) + f(right)) - 0.5 * speed * (right - left);
}

double burgers_stable_dt(const std::vector<double> &u, double dx, double cfl) {
    const double m = max_abs(u);
    return m > 0.0 ? cfl * dx / m : cfl * dx;
}

void burgers1d_step(std::vector<double> &u, double dx, double dt,
                    BurgersFlux flux, Limiter limiter) {
    const std::size_t n = u.size();
    if (n < 3) {
        throw std::invalid_argument("burgers1d_step: need at least 3 cells");
    }
    if (limiter == Limiter::None) {
        const std::vector<double> l0 = rhs(u, dx, flux, limiter);
        for (std::size_t i = 0; i < n; ++i) {
            u[i] += dt * l0[i];
        }
        return;
    }
    const std::vector<double> l0 = rhs(u, dx, flux, limiter);
    std::vector<double> u1(n), u2(n);
    for (std::size_t i = 0; i < n; ++i) {
        u1[i] = u[i] + dt * l0[i];
    }
    const std::vector<double> l1 = rhs(u1, dx, flux, limiter);
    for (std::size_t i = 0; i < n; ++i) {
        u2[i] = 0.75 * u[i] + 0.25 * (u1[i] + dt * l1[i]);
    }
    const std::vector<double> l2 = rhs(u2, dx, flux, limiter);
    for (std::size_t i = 0; i < n; ++i) {
        u[i] = u[i] / 3.0 + 2.0 / 3.0 * (u2[i] + dt * l2[i]);
    }
}

int burgers1d_run(std::vector<double> &u, double dx, double t_end, double cfl,
                  BurgersFlux flux, Limiter limiter) {
    double t = 0.0;
    int steps = 0;
    while (t < t_end - 1e-14) {
        const double dt = std::min(burgers_stable_dt(u, dx, cfl), t_end - t);
        burgers1d_step(u, dx, dt, flux, limiter);
        t += dt;
        ++steps;
    }
    return steps;
}

} // namespace nscpu
