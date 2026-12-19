// The 1D model problems side by side, written as CSV for plotting.
//
//     ./schemes1d out=.
//
//   advection_square.csv  a square wave after one trip around the domain,
//                         with every advection scheme and limiter
//   burgers_shock.csv     a sine wave steepening into a shock
//   heat_schemes.csv      FTCS / BTCS / Crank-Nicolson at a large time step
#include "args.hpp"
#include "nscpu/nscpu.hpp"

#include <iostream>

using namespace nscpu;

int main(int argc, char **argv) {
    const Args args(argc, argv);
    const std::string out = args.get("out", std::string("."));

    { // Advection of a square wave once around [0, 1].
        const int n = 200;
        const double dx = 1.0 / n, dt = 0.5 * dx;
        std::vector<double> x(n), init(n);
        for (int i = 0; i < n; ++i) {
            x[i] = (i + 0.5) * dx;
            init[i] = (x[i] > 0.25 && x[i] < 0.5) ? 1.0 : 0.0;
        }
        std::vector<std::vector<double>> cols{x, init};
        std::vector<std::string> names{"x", "exact"};
        auto run = [&](const std::string &name, AdvectionScheme s, Limiter l) {
            std::vector<double> u = init;
            advection1d_run(u, 1.0, dx, dt, 2 * n, s, l);
            names.push_back(name);
            cols.push_back(u);
        };
        run("upwind", AdvectionScheme::Upwind, Limiter::None);
        run("lax_friedrichs", AdvectionScheme::LaxFriedrichs, Limiter::None);
        run("lax_wendroff", AdvectionScheme::LaxWendroff, Limiter::None);
        run("muscl_minmod", AdvectionScheme::MUSCL, Limiter::Minmod);
        run("muscl_vanleer", AdvectionScheme::MUSCL, Limiter::VanLeer);
        run("muscl_superbee", AdvectionScheme::MUSCL, Limiter::Superbee);
        write_csv(out + "/advection_square.csv", names, cols);
    }
    { // Burgers: smooth data turning into a shock.
        const int n = 400;
        const double dx = 1.0 / n;
        std::vector<double> x(n), u(n);
        for (int i = 0; i < n; ++i) {
            x[i] = (i + 0.5) * dx;
            u[i] = 0.5 + 0.5 * std::sin(2 * pi * x[i]);
        }
        std::vector<std::vector<double>> cols{x, u};
        std::vector<std::string> names{"x", "t0"};
        for (double t : {0.2, 0.4, 0.6}) {
            burgers1d_run(u, dx, 0.2, 0.4, BurgersFlux::Godunov, Limiter::VanLeer);
            names.push_back("t" + std::to_string(static_cast<int>(t * 10)));
            cols.push_back(u);
        }
        write_csv(out + "/burgers_shock.csv", names, cols);
    }
    { // Heat equation with r = alpha dt / dx^2 = 2 (FTCS is unstable here).
        const int n = 50;
        const double dx = 1.0 / n, dt = 2.0 * dx * dx;
        std::vector<double> x(n + 1), u0(n + 1);
        for (int i = 0; i <= n; ++i) {
            x[i] = i * dx;
            u0[i] = (x[i] > 0.4 && x[i] < 0.6) ? 1.0 : 0.0;
        }
        std::vector<std::vector<double>> cols{x, u0};
        std::vector<std::string> names{"x", "initial"};
        for (auto [name, s] : {std::pair{"btcs", HeatScheme::BTCS},
                               std::pair{"crank_nicolson", HeatScheme::CrankNicolson},
                               std::pair{"ftcs", HeatScheme::FTCS}}) {
            std::vector<double> u = u0;
            heat1d_run(u, 1.0, dx, dt, 10, s);
            names.push_back(name);
            cols.push_back(u);
        }
        write_csv(out + "/heat_schemes.csv", names, cols);
    }
    std::cout << "wrote advection_square.csv, burgers_shock.csv, "
                 "heat_schemes.csv to "
              << out << '\n';
    return 0;
}
