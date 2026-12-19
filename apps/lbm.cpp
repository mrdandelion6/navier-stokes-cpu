// Lattice Boltzmann examples.
//
//     ./lbm case=poiseuille          force-driven channel vs the parabola
//     ./lbm case=cavity n=128 re=100 lid-driven cavity, compared with Ghia
#include "args.hpp"
#include "nscpu/nscpu.hpp"

#include <iostream>

using namespace nscpu;

int main(int argc, char **argv) {
    const Args args(argc, argv);
    const std::string which = args.get("case", std::string("cavity"));
    const std::string out = args.get("out", std::string("."));
    Timer timer;

    if (which == "poiseuille") {
        const int ny = args.get("ny", 32);
        const double tau = args.get("tau", 0.8), g = 1e-6;
        LatticeBoltzmann2D lbm(4, ny, tau);
        lbm.set_walls(false, true);
        lbm.set_body_force(g, 0.0);
        lbm.run(args.get("steps", 20000));
        Field2D rho, u, v;
        lbm.macroscopic(rho, u, v);
        Profile sim, exact;
        for (int j = 0; j < ny; ++j) {
            const double y = j + 0.5;
            sim.emplace_back(y / ny, u(0, j));
            exact.emplace_back(y / ny, g / (2 * lbm.viscosity()) * y * (ny - y));
        }
        write_profile_csv(out + "/poiseuille_lbm.csv", "y", "u", sim);
        write_profile_csv(out + "/poiseuille_exact.csv", "y", "u", exact);
        std::cout << "centre velocity: " << u(0, ny / 2) << " (exact "
                  << interpolate(exact, (ny / 2 + 0.5) / ny) << ")\n";
    } else {
        // Choose the lattice lid speed (Mach number) and get tau from Re:
        // Re = U n / nu,  nu = (tau - 1/2) / 3.
        const int n = args.get("n", 128);
        const double re = args.get("re", 100.0);
        const double lid = args.get("lid", 0.1);
        const double nu = lid * n / re;
        const double tau = 3.0 * nu + 0.5;
        std::cout << "LBM cavity " << n << "x" << n << ", Re = " << re
                  << ", tau = " << tau << ", threads = " << max_threads()
                  << '\n';
        LatticeBoltzmann2D lbm(n, n, tau);
        lbm.set_walls(true, true, lid);
        // Run for about 40 lid-crossing times.
        const int steps = args.get("steps", static_cast<int>(40.0 * n / lid));
        lbm.run(steps);
        Field2D rho, u, v;
        lbm.macroscopic(rho, u, v);
        Profile uc{{0.0, 0.0}}, vc{{0.0, 0.0}};
        for (int j = 0; j < n; ++j) {
            uc.emplace_back((j + 0.5) / n,
                            0.5 * (u(n / 2 - 1, j) + u(n / 2, j)) / lid);
        }
        uc.emplace_back(1.0, 1.0);
        for (int i = 0; i < n; ++i) {
            vc.emplace_back((i + 0.5) / n,
                            0.5 * (v(i, n / 2 - 1) + v(i, n / 2)) / lid);
        }
        vc.emplace_back(1.0, 0.0);
        if (re == 100.0) {
            double e = 0.0;
            for (const auto &[y, ref] : ghia_re100_u()) {
                e = std::max(e, std::abs(interpolate(uc, y) - ref));
            }
            for (const auto &[x, ref] : ghia_re100_v()) {
                e = std::max(e, std::abs(interpolate(vc, x) - ref));
            }
            std::cout << "max difference from Ghia et al. (1982): " << e << '\n';
        }
        write_profile_csv(out + "/lbm_cavity_u.csv", "y", "u", uc);
        write_profile_csv(out + "/lbm_cavity_v.csv", "x", "v", vc);
        for (double &x : u.values()) {
            x /= lid;
        }
        write_ppm(out + "/lbm_cavity_u.ppm", u, -1.0, 1.0, std::max(1, 512 / n));
        std::cout << steps << " steps, "
                  << static_cast<double>(steps) * n * n / timer.seconds() / 1e6
                  << " million lattice updates per second\n";
    }
    std::cout << "done in " << timer.seconds() << " s\n";
    return 0;
}
