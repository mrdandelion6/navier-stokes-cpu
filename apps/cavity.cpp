// Lid-driven cavity with either formulation, compared against Ghia et al.
//
//     ./cavity method=projection n=64 re=100 solver=multigrid out=.
//     ./cavity method=vorticity n=64
//
// Writes cavity_u.csv / cavity_v.csv (centreline profiles), plus images of
// the velocity components or the vorticity.
#include "args.hpp"
#include "nscpu/nscpu.hpp"

#include <iostream>

using namespace nscpu;

namespace {

PoissonSolver parse_solver(const std::string &s) {
    if (s == "jacobi") {
        return PoissonSolver::Jacobi;
    }
    if (s == "gs") {
        return PoissonSolver::GaussSeidel;
    }
    if (s == "sor") {
        return PoissonSolver::SOR;
    }
    if (s == "multigrid" || s == "mg") {
        return PoissonSolver::Multigrid;
    }
    return PoissonSolver::CG;
}

void report(const Profile &u, const Profile &v, double re) {
    if (re != 100.0) {
        return;
    }
    double e = 0.0;
    for (const auto &[y, ref] : ghia_re100_u()) {
        e = std::max(e, std::abs(interpolate(u, y) - ref));
    }
    for (const auto &[x, ref] : ghia_re100_v()) {
        e = std::max(e, std::abs(interpolate(v, x) - ref));
    }
    std::cout << "max difference from Ghia et al. (1982): " << e << '\n';
}

} // namespace

int main(int argc, char **argv) {
    const Args args(argc, argv);
    const std::string method = args.get("method", std::string("projection"));
    const int n = args.get("n", 64);
    const double re = args.get("re", 100.0);
    const double tol = args.get("tol", 1e-4);
    const double t_max = args.get("tmax", 60.0);
    const std::string out = args.get("out", std::string("."));

    std::cout << "lid-driven cavity: " << method << ", " << n << "x" << n
              << ", Re = " << re << ", threads = " << max_threads() << '\n';
    Timer timer;
    if (method == "vorticity") {
        VorticityParams prm;
        prm.n = n;
        prm.reynolds = re;
        prm.stream_solver = parse_solver(args.get("solver", std::string("sor")));
        VorticityCavity2D c(prm);
        const SteadyResult r = c.run_to_steady(tol, t_max);
        std::cout << (r.converged ? "steady" : "NOT steady") << " after "
                  << r.steps << " steps (t = " << r.time << ") in "
                  << timer.seconds() << " s\n";
        report(c.u_centreline(), c.v_centreline(), re);
        write_profile_csv(out + "/cavity_u.csv", "y", "u", c.u_centreline());
        write_profile_csv(out + "/cavity_v.csv", "x", "v", c.v_centreline());
        write_ppm(out + "/cavity_vorticity.ppm", c.vorticity(), -5.0, 5.0);
        write_vtk(out + "/cavity_psi.vtk", "psi", c.streamfunction(), 1.0 / n);
    } else {
        CavityParams prm;
        prm.n = n;
        prm.reynolds = re;
        prm.donor_cell = args.get("donor", 0.0);
        prm.pressure_solver =
            parse_solver(args.get("solver", std::string("multigrid")));
        ProjectionCavity2D c(prm);
        const SteadyResult r = c.run_to_steady(tol, t_max);
        std::cout << (r.converged ? "steady" : "NOT steady") << " after "
                  << r.steps << " steps (t = " << r.time << ") in "
                  << timer.seconds() << " s\n"
                  << "last pressure solve: " << c.last_pressure_solve().iterations
                  << " " << to_string(prm.pressure_solver) << " iterations\n"
                  << "max |div u| = " << c.max_divergence() << '\n';
        report(c.u_centreline(), c.v_centreline(), re);
        write_profile_csv(out + "/cavity_u.csv", "y", "u", c.u_centreline());
        write_profile_csv(out + "/cavity_v.csv", "x", "v", c.v_centreline());
        Field2D u, v;
        c.cell_velocity(u, v);
        write_ppm(out + "/cavity_u.ppm", u, -1.0, 1.0);
        write_ppm(out + "/cavity_v.ppm", v, -0.5, 0.5);
        write_vtk(out + "/cavity_p.vtk", "p", c.pressure(), 1.0 / n);
    }
    std::cout << "wrote results to " << out << '\n';
    return 0;
}
