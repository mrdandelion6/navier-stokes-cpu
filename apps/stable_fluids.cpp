// The CPU port of the original CUDA demo: a swirling jet rising in a box.
//
//     ./stable_fluids n=64 steps=200 relax=jacobi pressure_iters=30 out=.
//     ./stable_fluids n=64 relax=rbgs pressure_iters=100
//
// Prints the divergence left after each projection (so you can see what the
// fixed iteration counts cost), the time per step, and writes a vertical
// slice of w as an image plus the full 3D velocity as VTK for ParaView.
#include "args.hpp"
#include "nscpu/nscpu.hpp"

#include <cstdio>
#include <iostream>

using namespace nscpu;

int main(int argc, char **argv) {
    const Args args(argc, argv);
    StableFluidsParams prm;
    prm.nx = prm.ny = prm.nz = args.get("n", 64);
    prm.dx = 1.0 / prm.nx;
    prm.dt = args.get("dt", 0.01);
    prm.nu = args.get("nu", 1e-4);
    prm.diffusion_iterations = args.get("diffusion_iters", 20);
    prm.pressure_iterations = args.get("pressure_iters", 30);
    prm.relaxation = args.get("relax", std::string("jacobi")) == "rbgs"
                         ? Relaxation::RedBlackGaussSeidel
                         : Relaxation::Jacobi;
    const int steps = args.get("steps", 200);
    const std::string out = args.get("out", std::string("."));

    StableFluids3D s(prm);
    std::cout << "stable fluids " << prm.nx << "^3, " << steps
              << " steps, threads = " << max_threads() << '\n';
    Timer timer;
    for (int k = 1; k <= steps; ++k) {
        s.step();
        if (k % (steps / 10 > 0 ? steps / 10 : 1) == 0) {
            std::printf("step %4d  t = %.2f  energy = %.4e  rms div = %.3e\n", k,
                        s.time(), s.kinetic_energy(), s.rms_divergence());
        }
    }
    const double secs = timer.seconds();
    std::printf("%.2f ms per step (%.1f million cell updates per second)\n",
                1e3 * secs / steps,
                static_cast<double>(steps) * prm.nx * prm.ny * prm.nz / secs /
                    1e6);

    // Vertical slice through the middle (x-z plane at j = n/2).
    Field2D slice(prm.nx, prm.nz);
    for (int k = 0; k < prm.nz; ++k) {
        for (int i = 0; i < prm.nx; ++i) {
            slice(i, k) = s.w()(i, prm.ny / 2, k);
        }
    }
    write_ppm(out + "/stable_fluids_w.ppm", slice, 0.0, 0.0,
              std::max(1, 512 / prm.nx));
    write_vtk_vector(out + "/stable_fluids_velocity.vtk", "velocity", s.u(),
                     s.v(), s.w(), prm.dx);
    std::cout << "wrote results to " << out << '\n';
    return 0;
}
