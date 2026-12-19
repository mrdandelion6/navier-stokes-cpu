#include "nscpu/config.hpp"
#include "nscpu/field.hpp"
#include "nscpu/heat1d.hpp"
#include "test.hpp"

using namespace nscpu;

namespace {

// u(x, 0) = sin(pi x) on [0, 1] with u = 0 at both ends decays as
// exp(-alpha pi^2 t) sin(pi x). Returns the max error at time t_end.
double heat_error(int n, double dt, double t_end, HeatScheme scheme) {
    const double alpha = 1.0, dx = 1.0 / n;
    std::vector<double> u(n + 1);
    for (int i = 0; i <= n; ++i) {
        u[i] = std::sin(pi * i * dx);
    }
    const int steps = static_cast<int>(std::lround(t_end / dt));
    heat1d_run(u, alpha, dx, dt, steps, scheme);
    const double decay = std::exp(-alpha * pi * pi * steps * dt);
    double err = 0.0;
    for (int i = 0; i <= n; ++i) {
        err = std::max(err, std::abs(u[i] - decay * std::sin(pi * i * dx)));
    }
    return err;
}

} // namespace

TEST_CASE("FTCS is second order in space at a fixed diffusion number") {
    // dt = 0.4 dx^2: the time error is O(dt) = O(dx^2) too.
    const double e1 = heat_error(20, 0.4 / 400.0, 0.1, HeatScheme::FTCS);
    const double e2 = heat_error(40, 0.4 / 1600.0, 0.1, HeatScheme::FTCS);
    CHECK_NEAR(observed_order(e1, e2), 2.0, 0.15);
}

TEST_CASE("FTCS blows up above the stability limit r = 1/2") {
    const int n = 40;
    const double dx = 1.0 / n, dt = 0.6 * dx * dx;
    std::vector<double> u(n + 1);
    for (int i = 0; i <= n; ++i) {
        // A smooth mode plus a tiny bit of the highest-frequency mode, which
        // is the one that grows when r > 1/2.
        u[i] = std::sin(pi * i * dx) + 1e-10 * ((i % 2) ? 1.0 : -1.0);
    }
    u.front() = u.back() = 0.0;
    heat1d_run(u, 1.0, dx, dt, 400, HeatScheme::FTCS);
    CHECK_LT(1e3, max_abs(u));
}

TEST_CASE("BTCS is stable at any time step and first order in time") {
    // Huge diffusion number (r = 100): still stable.
    CHECK_LT(heat_error(100, 0.01, 0.1, HeatScheme::BTCS), 0.1);
    // With a fine grid the time error dominates: halving dt halves it.
    const double e1 = heat_error(400, 0.004, 0.2, HeatScheme::BTCS);
    const double e2 = heat_error(400, 0.002, 0.2, HeatScheme::BTCS);
    CHECK_NEAR(observed_order(e1, e2), 1.0, 0.1);
}

TEST_CASE("Crank-Nicolson is second order in time and space") {
    const double e1 = heat_error(40, 1.0 / 40.0, 0.2, HeatScheme::CrankNicolson);
    const double e2 = heat_error(80, 1.0 / 80.0, 0.2, HeatScheme::CrankNicolson);
    CHECK_NEAR(observed_order(e1, e2), 2.0, 0.15);
}

TEST_CASE("boundary values are never touched") {
    std::vector<double> u{1.0, 0.0, 0.0, 0.0, 2.0};
    for (HeatScheme s :
         {HeatScheme::FTCS, HeatScheme::BTCS, HeatScheme::CrankNicolson}) {
        std::vector<double> v = u;
        heat1d_run(v, 1.0, 0.25, 0.01, 50, s);
        CHECK(v.front() == 1.0);
        CHECK(v.back() == 2.0);
    }
}
