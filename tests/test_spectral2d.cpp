#include "nscpu/config.hpp"
#include "nscpu/spectral2d.hpp"
#include "test.hpp"

#include <random>

using namespace nscpu;

namespace {

// Taylor-Green vortex: u = sin x cos y, v = -cos x sin y, w = 2 sin x sin y.
// The nonlinear term vanishes, so it simply decays as exp(-2 nu t).
Field2D taylor_green(int n) {
    Field2D w(n, n);
    const double h = 2 * pi / n;
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i) {
            w(i, j) = 2.0 * std::sin(i * h) * std::sin(j * h);
        }
    }
    return w;
}

// A random smooth vorticity field (a few low modes).
Field2D random_field(int n, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> amp(-1.0, 1.0), phase(0.0, 2 * pi);
    Field2D w(n, n);
    const double h = 2 * pi / n;
    for (int kx = 1; kx <= 4; ++kx) {
        for (int ky = 1; ky <= 4; ++ky) {
            const double a = amp(rng), px = phase(rng), py = phase(rng);
            for (int j = 0; j < n; ++j) {
                for (int i = 0; i < n; ++i) {
                    w(i, j) += a * std::sin(kx * i * h + px) *
                               std::sin(ky * j * h + py);
                }
            }
        }
    }
    return w;
}

} // namespace

TEST_CASE("Taylor-Green vortex decays at the exact rate") {
    const int n = 32;
    const double nu = 0.05;
    SpectralSolver2D s(n, nu);
    s.set_vorticity(taylor_green(n));
    s.run_until(1.0, 0.01);
    const Field2D w = s.vorticity();
    const Field2D exact = taylor_green(n);
    const double decay = std::exp(-2.0 * nu * 1.0);
    double err = 0.0;
    for (std::size_t k = 0; k < w.size(); ++k) {
        err = std::max(err, std::abs(w.values()[k] - decay * exact.values()[k]));
    }
    CHECK_LT(err, 1e-9);
}

TEST_CASE("velocity from vorticity matches Taylor-Green and is divergence-free") {
    const int n = 32;
    SpectralSolver2D s(n, 0.0);
    s.set_vorticity(taylor_green(n));
    Field2D u, v;
    s.velocity(u, v);
    const double h = 2 * pi / n;
    double err = 0.0;
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i) {
            err = std::max(err, std::abs(u(i, j) - std::sin(i * h) * std::cos(j * h)));
            err = std::max(err, std::abs(v(i, j) + std::cos(i * h) * std::sin(j * h)));
        }
    }
    CHECK_LT(err, 1e-12);
    CHECK_NEAR(s.kinetic_energy(), 0.25, 1e-12); // mean of (u^2 + v^2) / 2
}

TEST_CASE("inviscid flow conserves energy (dealiased)") {
    SpectralSolver2D s(64, 0.0);
    s.set_vorticity(random_field(64, 1));
    const double e0 = s.kinetic_energy();
    s.run_until(1.0, 0.005, 0.3);
    CHECK_NEAR(s.kinetic_energy(), e0, 1e-4 * e0);
}

TEST_CASE("viscous flow loses energy monotonically") {
    SpectralSolver2D s(32, 0.02);
    s.set_vorticity(random_field(32, 2));
    double prev = s.kinetic_energy();
    for (int k = 0; k < 10; ++k) {
        s.run_until(s.time() + 0.1, 0.01);
        const double e = s.kinetic_energy();
        CHECK_LT(e, prev);
        prev = e;
    }
}

TEST_CASE("time stepping is fourth order (RK4)") {
    // A flow with a non-trivial nonlinear term, compared against a run with
    // a much smaller step.
    auto run = [](double dt) {
        SpectralSolver2D s(32, 0.01);
        s.set_vorticity(random_field(32, 3));
        const int steps = static_cast<int>(std::lround(0.5 / dt));
        for (int k = 0; k < steps; ++k) {
            s.step(dt);
        }
        return s.vorticity();
    };
    // dt must be well inside RK4's stability region for the observed order
    // to show (k_max |u| dt of order 1 is not).
    const Field2D ref = run(0.0005);
    const Field2D a = run(0.01), b = run(0.005);
    double ea = 0.0, eb = 0.0;
    for (std::size_t k = 0; k < ref.size(); ++k) {
        ea = std::max(ea, std::abs(a.values()[k] - ref.values()[k]));
        eb = std::max(eb, std::abs(b.values()[k] - ref.values()[k]));
    }
    CHECK_NEAR(observed_order(ea, eb), 4.0, 0.3);
}
