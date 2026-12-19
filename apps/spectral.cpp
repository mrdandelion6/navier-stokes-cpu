// Pseudo-spectral 2D turbulence: a double shear layer rolling up into
// vortices (a classic test from Bell, Colella & Glaz 1989).
//
//     ./spectral n=256 nu=1e-4 t=8 frames=8 out=.
//
// Writes spectral_wNN.ppm (vorticity images) and prints energy and
// enstrophy, which should both decay slowly at small viscosity.
#include "args.hpp"
#include "nscpu/nscpu.hpp"

#include <cstdio>
#include <iostream>

using namespace nscpu;

int main(int argc, char **argv) {
    const Args args(argc, argv);
    const int n = args.get("n", 256);
    const double nu = args.get("nu", 1e-4);
    const double t_end = args.get("t", 8.0);
    const int frames = args.get("frames", 8);
    const std::string out = args.get("out", std::string("."));

    // Two thin shear layers (tanh profiles) at y = pi/2 and 3 pi/2, with a
    // small sinusoidal kick that triggers the Kelvin-Helmholtz instability.
    const double rho = 30.0 / (2 * pi), delta = 0.05;
    const double h = 2 * pi / n;
    Field2D w(n, n);
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i) {
            const double x = i * h, y = j * h;
            // u = tanh((y - pi/2) rho) for y <= pi, tanh((3pi/2 - y) rho) else
            // v = delta sin(x);  w = dv/dx - du/dy
            const double du_dy =
                y <= pi ? rho / std::pow(std::cosh(rho * (y - pi / 2)), 2)
                        : -rho / std::pow(std::cosh(rho * (3 * pi / 2 - y)), 2);
            w(i, j) = delta * std::cos(x) - du_dy;
        }
    }

    SpectralSolver2D s(n, nu);
    s.set_vorticity(w);
    std::cout << "spectral shear layer: " << n << "x" << n << ", nu = " << nu
              << ", threads = " << max_threads() << '\n';
    Timer timer;
    for (int f = 0; f <= frames; ++f) {
        if (f > 0) {
            s.run_until(t_end * f / frames, 0.01, 0.5);
        }
        char name[64];
        std::snprintf(name, sizeof name, "/spectral_w%02d.ppm", f);
        write_ppm(out + name, s.vorticity(), -10.0, 10.0, std::max(1, 512 / n));
        std::cout << "t = " << s.time() << "  energy = " << s.kinetic_energy()
                  << "  enstrophy = " << s.enstrophy() << '\n';
    }
    std::cout << "done in " << timer.seconds() << " s\n";
    return 0;
}
