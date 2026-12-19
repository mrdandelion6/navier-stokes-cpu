#include "nscpu/burgers1d.hpp"
#include "nscpu/config.hpp"
#include "nscpu/field.hpp"
#include "test.hpp"

using namespace nscpu;

namespace {

std::vector<double> step_data(int n, double left, double right) {
    std::vector<double> u(n);
    for (int i = 0; i < n; ++i) {
        u[i] = (i + 0.5) / n < 0.5 ? left : right;
    }
    return u;
}

// Exact smooth solution before the shock forms: u = u0(x - u t), solved by
// fixed-point iteration (converges while t < breaking time).
double exact_smooth(double x, double t) {
    auto u0 = [](double s) { return 0.5 + 0.25 * std::sin(2 * pi * s); };
    double u = u0(x);
    for (int it = 0; it < 200; ++it) {
        u = u0(x - u * t);
    }
    return u;
}

double smooth_error(int n, BurgersFlux flux, Limiter lim) {
    std::vector<double> u(n);
    const double dx = 1.0 / n;
    for (int i = 0; i < n; ++i) {
        u[i] = exact_smooth((i + 0.5) * dx, 0.0);
    }
    const double t = 0.3; // breaking time is 1 / (0.25 * 2 pi) = 0.64
    burgers1d_run(u, dx, t, 0.4, flux, lim);
    // Mean absolute (L1) error: the limiters clip the slope at the extrema,
    // which caps the max error at first order (see test_advection1d).
    double err = 0.0;
    for (int i = 0; i < n; ++i) {
        err += std::abs(u[i] - exact_smooth((i + 0.5) * dx, t));
    }
    return err / n;
}

} // namespace

TEST_CASE("numerical fluxes are consistent: F(u, u) = u^2 / 2") {
    for (double u : {-2.0, -0.3, 0.0, 0.7, 3.0}) {
        CHECK_NEAR(godunov_flux_burgers(u, u), 0.5 * u * u, 1e-15);
        CHECK_NEAR(rusanov_flux_burgers(u, u), 0.5 * u * u, 1e-15);
    }
}

TEST_CASE("Godunov flux picks the right Riemann solution") {
    CHECK_NEAR(godunov_flux_burgers(1.0, 0.0), 0.5, 0.0);   // shock, s > 0
    CHECK_NEAR(godunov_flux_burgers(0.0, -1.0), 0.5, 0.0);  // shock, s < 0
    CHECK_NEAR(godunov_flux_burgers(-1.0, 1.0), 0.0, 0.0);  // transonic fan
    CHECK_NEAR(godunov_flux_burgers(1.0, 2.0), 0.5, 0.0);   // fan moving right
}

TEST_CASE("smooth solution converges before the shock forms") {
    const double first = observed_order(
        smooth_error(200, BurgersFlux::Godunov, Limiter::None),
        smooth_error(400, BurgersFlux::Godunov, Limiter::None));
    CHECK_NEAR(first, 1.0, 0.2);
    const double second = observed_order(
        smooth_error(200, BurgersFlux::Godunov, Limiter::MC),
        smooth_error(400, BurgersFlux::Godunov, Limiter::MC));
    CHECK_LT(1.5, second);
}

TEST_CASE("shock moves at the Rankine-Hugoniot speed (uL + uR) / 2") {
    for (BurgersFlux flux : {BurgersFlux::Godunov, BurgersFlux::Rusanov}) {
        for (Limiter lim : {Limiter::None, Limiter::VanLeer}) {
            const int n = 400;
            std::vector<double> u = step_data(n, 1.0, 0.0);
            burgers1d_run(u, 1.0 / n, 0.3, 0.4, flux, lim);
            // Shock started at 0.5 with speed 0.5: now at 0.65. Find where
            // u crosses 1/2 between 0.55 and 0.9.
            double where = -1.0;
            for (int i = static_cast<int>(0.55 * n); i < 0.9 * n; ++i) {
                if (u[i] >= 0.5 && u[i + 1] < 0.5) {
                    where = (i + 1.0) / n;
                }
            }
            CHECK_NEAR(where, 0.65, 3.0 / n);
        }
    }
}

TEST_CASE("transonic rarefaction opens into a fan (no expansion shock)") {
    const int n = 400;
    std::vector<double> u = step_data(n, -1.0, 1.0);
    const double t = 0.2;
    burgers1d_run(u, 1.0 / n, t, 0.4, BurgersFlux::Godunov, Limiter::VanLeer);
    // Exact: u = (x - 0.5) / t inside |x - 0.5| < t.
    for (double x : {0.45, 0.5, 0.55, 0.6}) {
        const int i = static_cast<int>(x * n);
        CHECK_NEAR(u[i], ((i + 0.5) / n - 0.5) / t, 0.05);
    }
}

TEST_CASE("total of u is conserved") {
    std::vector<double> u = step_data(300, 2.0, -1.0);
    const double before = sum(u);
    burgers1d_run(u, 1.0 / 300, 0.5, 0.4, BurgersFlux::Rusanov,
                  Limiter::Minmod);
    CHECK_NEAR(sum(u), before, 1e-10);
}
