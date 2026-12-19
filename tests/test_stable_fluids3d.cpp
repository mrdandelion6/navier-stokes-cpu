#include "nscpu/config.hpp"
#include "nscpu/stable_fluids3d.hpp"
#include "test.hpp"

using namespace nscpu;

namespace {

StableFluidsParams small(int n) {
    StableFluidsParams p;
    p.nx = p.ny = p.nz = n;
    p.dx = 1.0 / n;
    p.dt = 0.02;
    p.nu = 1e-3;
    return p;
}

// Fill the grid with a pure gradient field grad(phi), for
// phi = cos(pi x / L) cos(pi y / L) cos(pi z / L) with the walls at 0 and L.
// Its normal component vanishes on the walls (so the no-slip wall step does
// not interfere), and all of it should be projected away.
void gradient_field(StableFluids3D &s) {
    const auto &p = s.params();
    const double L = (p.nx - 1) * p.dx, c = pi / L;
    for (int k = 1; k < p.nz - 1; ++k) {
        for (int j = 1; j < p.ny - 1; ++j) {
            for (int i = 1; i < p.nx - 1; ++i) {
                const double x = i * p.dx, y = j * p.dx, z = k * p.dx;
                s.u()(i, j, k) = -c * std::sin(c * x) * std::cos(c * y) *
                                 std::cos(c * z);
                s.v()(i, j, k) = -c * std::cos(c * x) * std::sin(c * y) *
                                 std::cos(c * z);
                s.w()(i, j, k) = -c * std::cos(c * x) * std::cos(c * y) *
                                 std::sin(c * z);
            }
        }
    }
}

} // namespace

TEST_CASE("projection removes most of a gradient field") {
    for (Relaxation r : {Relaxation::Jacobi, Relaxation::RedBlackGaussSeidel}) {
        StableFluidsParams p = small(24);
        p.relaxation = r;
        p.pressure_iterations = 2000; // converge the pressure properly
        StableFluids3D s(p);
        gradient_field(s);
        const double before = s.rms_divergence();
        const double e_before = s.kinetic_energy();
        s.project();
        CHECK_LT(s.rms_divergence(), 0.1 * before);
        CHECK_LT(s.kinetic_energy(), 0.1 * e_before);
    }
}

TEST_CASE("30 Jacobi sweeps (the CUDA setting) leave most divergence behind") {
    // This is why the CPU version defaults are worth revisiting: a fixed,
    // small number of Jacobi sweeps barely touches the smooth part of the
    // error.
    StableFluidsParams p = small(24);
    StableFluids3D few(p);
    gradient_field(few);
    few.project();
    p.pressure_iterations = 2000;
    StableFluids3D many(p);
    gradient_field(many);
    many.project();
    CHECK_LT(5.0 * many.rms_divergence(), few.rms_divergence());
}

TEST_CASE("red-black Gauss-Seidel beats Jacobi at equal sweeps") {
    StableFluidsParams p = small(24);
    p.pressure_iterations = 60;
    StableFluids3D jac(p);
    p.relaxation = Relaxation::RedBlackGaussSeidel;
    StableFluids3D rb(p);
    gradient_field(jac);
    gradient_field(rb);
    jac.project();
    rb.project();
    CHECK_LT(rb.rms_divergence(), jac.rms_divergence());
}

TEST_CASE("without the source, kinetic energy never grows") {
    StableFluidsParams p = small(20);
    StableFluids3D s(p);
    // Run the jet for a while, then switch it off.
    for (int k = 0; k < 20; ++k) {
        s.step();
    }
    StableFluidsParams q = p;
    q.source = false;
    StableFluids3D t(q);
    t.u() = s.u();
    t.v() = s.v();
    t.w() = s.w();
    double prev = t.kinetic_energy();
    CHECK_LT(0.0, prev);
    for (int k = 0; k < 30; ++k) {
        t.step();
        const double e = t.kinetic_energy();
        CHECK_LT(e, prev * (1.0 + 1e-12));
        prev = e;
    }
}

TEST_CASE("the jet pushes fluid upwards") {
    StableFluids3D s(small(20));
    for (int k = 0; k < 30; ++k) {
        s.step();
    }
    double wsum = 0.0;
    for (double x : s.w().values()) {
        wsum += x;
    }
    CHECK_LT(0.0, wsum);
    // Walls stay at rest.
    CHECK(s.u()(0, 5, 5) == 0.0);
    CHECK(s.w()(5, 5, 19) == 0.0);
}

TEST_CASE("Jacobi results do not depend on the number of threads") {
    const int threads = max_threads();
    StableFluidsParams p = small(16);
    set_threads(1);
    StableFluids3D a(p);
    for (int k = 0; k < 5; ++k) {
        a.step();
    }
    set_threads(threads);
    StableFluids3D b(p);
    for (int k = 0; k < 5; ++k) {
        b.step();
    }
    CHECK(a.u().values() == b.u().values());
    CHECK(a.w().values() == b.w().values());
}
