#include "nscpu/cavity.hpp"
#include "test.hpp"

using namespace nscpu;

namespace {

// Largest difference from Ghia et al. at their sample points.
double ghia_error(const Profile &u, const Profile &v) {
    double e = 0.0;
    for (const auto &[y, ref] : ghia_re100_u()) {
        e = std::max(e, std::abs(interpolate(u, y) - ref));
    }
    for (const auto &[x, ref] : ghia_re100_v()) {
        e = std::max(e, std::abs(interpolate(v, x) - ref));
    }
    return e;
}

} // namespace

TEST_CASE("interpolate a profile") {
    const Profile p{{0.0, 0.0}, {1.0, 2.0}, {2.0, 0.0}};
    CHECK_NEAR(interpolate(p, 0.5), 1.0, 1e-15);
    CHECK_NEAR(interpolate(p, 1.5), 1.0, 1e-15);
    CHECK_NEAR(interpolate(p, -1.0), 0.0, 0.0);
    CHECK_NEAR(interpolate(p, 3.0), 0.0, 0.0);
}

TEST_CASE("projection method: velocity is discretely divergence-free") {
    CavityParams prm;
    prm.n = 16;
    ProjectionCavity2D c(prm);
    for (int k = 0; k < 20; ++k) {
        c.step();
    }
    CHECK_LT(c.max_divergence(), 1e-5);
}

TEST_CASE("projection method matches Ghia et al. at Re = 100") {
    CavityParams prm;
    prm.n = 48;
    prm.pressure_solver = PoissonSolver::Multigrid;
    ProjectionCavity2D c(prm);
    const SteadyResult r = c.run_to_steady(1e-4, 40.0);
    CHECK(r.converged);
    const double err = ghia_error(c.u_centreline(), c.v_centreline());
    std::cout << "    projection n=48: max error vs Ghia = " << err << '\n';
    CHECK_LT(err, 0.015);
}

TEST_CASE("projection method: refining the grid gets closer to Ghia") {
    double errs[2];
    int idx = 0;
    for (int n : {16, 32}) {
        CavityParams prm;
        prm.n = n;
        ProjectionCavity2D c(prm);
        c.run_to_steady(1e-4, 40.0);
        errs[idx++] = ghia_error(c.u_centreline(), c.v_centreline());
    }
    CHECK_LT(errs[1], 0.6 * errs[0]);
}

TEST_CASE("vorticity-streamfunction matches Ghia et al. at Re = 100") {
    VorticityParams prm;
    prm.n = 48;
    VorticityCavity2D c(prm);
    const SteadyResult r = c.run_to_steady(1e-3, 40.0);
    CHECK(r.converged);
    const double err = ghia_error(c.u_centreline(), c.v_centreline());
    std::cout << "    vorticity n=48: max error vs Ghia = " << err << '\n';
    CHECK_LT(err, 0.01);
}

TEST_CASE("both formulations agree with each other") {
    CavityParams p1;
    p1.n = 32;
    ProjectionCavity2D a(p1);
    a.run_to_steady(1e-4, 40.0);
    VorticityParams p2;
    p2.n = 32;
    VorticityCavity2D b(p2);
    b.run_to_steady(1e-3, 40.0);
    double diff = 0.0;
    for (double y = 0.05; y < 1.0; y += 0.05) {
        diff = std::max(diff, std::abs(interpolate(a.u_centreline(), y) -
                                       interpolate(b.u_centreline(), y)));
    }
    CHECK_LT(diff, 0.04);
}
