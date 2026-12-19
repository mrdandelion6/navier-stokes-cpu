#include "nscpu/config.hpp"
#include "nscpu/lbm2d.hpp"
#include "test.hpp"

using namespace nscpu;

TEST_CASE("equilibrium has the right moments") {
    const double rho = 1.3, u = 0.05, v = -0.02;
    double r = 0.0, mx = 0.0, my = 0.0;
    for (int q = 0; q < 9; ++q) {
        const double f = LatticeBoltzmann2D::equilibrium(q, rho, u, v);
        r += f;
        mx += f * LatticeBoltzmann2D::ex[q];
        my += f * LatticeBoltzmann2D::ey[q];
    }
    CHECK_NEAR(r, rho, 1e-14);
    CHECK_NEAR(mx, rho * u, 1e-14);
    CHECK_NEAR(my, rho * v, 1e-14);
}

TEST_CASE("a fluid at rest stays at rest") {
    LatticeBoltzmann2D lbm(16, 16, 0.8);
    lbm.set_walls(true, true);
    lbm.run(100);
    Field2D rho, u, v;
    lbm.macroscopic(rho, u, v);
    CHECK_LT(max_abs(u), 1e-15);
    CHECK_LT(max_abs(v), 1e-15);
}

TEST_CASE("Poiseuille flow: force-driven channel gives the exact parabola") {
    // Periodic in x, walls at y = -1/2 and y = ny - 1/2 (halfway bounce-back).
    const int nx = 4, ny = 32;
    const double tau = 0.8, g = 1e-6;
    LatticeBoltzmann2D lbm(nx, ny, tau);
    lbm.set_walls(false, true);
    lbm.set_body_force(g, 0.0);
    lbm.run(20000);
    Field2D rho, u, v;
    lbm.macroscopic(rho, u, v);
    const double nu = lbm.viscosity();
    const double H = ny;
    double err = 0.0, umax = 0.0;
    for (int j = 0; j < ny; ++j) {
        const double y = j + 0.5;
        const double exact = g / (2.0 * nu) * y * (H - y);
        err = std::max(err, std::abs(u(0, j) - exact));
        umax = std::max(umax, exact);
    }
    CHECK_LT(err / umax, 0.01);
    CHECK_LT(max_abs(v), 1e-12);
}

TEST_CASE("mass is conserved exactly, walls or not") {
    for (bool walls : {false, true}) {
        LatticeBoltzmann2D lbm(20, 20, 0.7);
        lbm.set_walls(walls, walls, walls ? 0.05 : 0.0);
        Field2D rho(20, 20, 1.0), u(20, 20), v(20, 20);
        for (int j = 0; j < 20; ++j) {
            for (int i = 0; i < 20; ++i) {
                rho(i, j) = 1.0 + 0.01 * std::sin(0.3 * i + 0.2 * j);
                u(i, j) = 0.02 * std::cos(0.4 * j);
            }
        }
        lbm.initialize(rho, u, v);
        const double before = lbm.total_mass();
        lbm.run(500);
        CHECK_NEAR(lbm.total_mass(), before, 1e-10 * before);
    }
}

TEST_CASE("Taylor-Green vortex decays at the viscous rate exp(-2 nu k^2 t)") {
    const int n = 64;
    const double tau = 0.8, U = 0.02, k = 2 * pi / n;
    LatticeBoltzmann2D lbm(n, n, tau);
    Field2D rho(n, n, 1.0), u(n, n), v(n, n);
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i) {
            u(i, j) = -U * std::cos(k * i) * std::sin(k * j);
            v(i, j) = U * std::sin(k * i) * std::cos(k * j);
        }
    }
    lbm.initialize(rho, u, v);
    const int steps = 2000;
    lbm.run(steps);
    Field2D r2, u2, v2;
    lbm.macroscopic(r2, u2, v2);
    const double expected = std::exp(-2.0 * lbm.viscosity() * k * k * steps);
    CHECK_NEAR(max_abs(u2) / U, expected, 0.01 * expected);
}

TEST_CASE("a moving lid drags the fluid along") {
    LatticeBoltzmann2D lbm(32, 32, 0.6);
    lbm.set_walls(true, true, 0.1);
    lbm.run(3000);
    Field2D rho, u, v;
    lbm.macroscopic(rho, u, v);
    CHECK_LT(0.03, u(16, 31));  // fast near the lid, in the lid direction
    CHECK_LT(u(16, 8), 0.0);    // return flow lower down
}
