#pragma once

#include "nscpu/field.hpp"
#include "nscpu/poisson.hpp"

#include <utility>
#include <vector>

namespace nscpu {

// The lid-driven cavity: fluid in the unit square, three walls at rest and
// the top wall (the lid) sliding to the right at speed U. It is the standard
// first test for any incompressible Navier-Stokes code, because Ghia, Ghia &
// Shin (1982) tabulated very accurate centreline velocities to compare with.

// A (position, value) sample along a line through the cavity.
using Profile = std::vector<std::pair<double, double>>;

// Linear interpolation of a profile (sorted by position).
double interpolate(const Profile &profile, double x);

// Ghia et al. (1982), Re = 100: u along the vertical centreline x = 0.5 as
// (y, u), and v along the horizontal centreline y = 0.5 as (x, v).
const Profile &ghia_re100_u();
const Profile &ghia_re100_v();

struct SteadyResult {
    int steps = 0;
    double time = 0.0;
    double change = 0.0; // max |du/dt| at the end
    bool converged = false;
};

// ---------------------------------------------------------------------------
// Chorin's projection method on a staggered (MAC) grid.
//
// p sits at cell centres, u on the vertical faces and v on the horizontal
// faces of each cell. Each step:
//   1. F, G = u, v + dt (nu lap - advection)       (explicit predictor)
//   2. lap(p) = div(F, G) / dt                     (pressure Poisson, Neumann)
//   3. u, v = F, G - dt grad(p)                    (projection)
// On the staggered grid the discrete div(grad p) is exactly the 5-point
// Laplacian, so step 3 makes the discrete divergence vanish up to the
// Poisson tolerance.
// ---------------------------------------------------------------------------
struct CavityParams {
    int n = 32;                 // cells per side
    double reynolds = 100.0;    // Re = U L / nu
    double lid_velocity = 1.0;  // U
    double safety = 0.5;        // fraction of the stability limit used for dt
    double donor_cell = 0.0;    // 0 = central advection, 1 = full upwind
    PoissonSolver pressure_solver = PoissonSolver::CG;
    double pressure_tolerance = 1e-8;
};

class ProjectionCavity2D {
  public:
    explicit ProjectionCavity2D(const CavityParams &params);

    double stable_dt() const;
    // One time step with the stable dt (or `dt` if it is positive).
    double step(double dt = 0.0);
    SteadyResult run_to_steady(double tolerance = 1e-5, double t_max = 60.0);

    Profile u_centreline() const; // (y, u) on x = 0.5
    Profile v_centreline() const; // (x, v) on y = 0.5
    // max |div u| over the cells (should be ~ the Poisson tolerance).
    double max_divergence() const;
    // Velocity averaged to cell centres, and the pressure.
    void cell_velocity(Field2D &u, Field2D &v) const;
    Field2D pressure() const { return p_; }

    double time() const { return t_; }
    double nu() const { return nu_; }
    double h() const { return h_; }
    const SolveStats &last_pressure_solve() const { return last_solve_; }

  private:
    void apply_boundary();

    CavityParams prm_;
    int n_;
    double h_, nu_, t_ = 0.0;
    Field2D u_, v_; // with ghost layers, indexed as in the notes
    Field2D f_, g_;
    Field2D p_, rhs_;
    SolveStats last_solve_;
};

// ---------------------------------------------------------------------------
// The vorticity-streamfunction formulation on a node grid.
//
// In 2D, taking the curl of the momentum equation removes the pressure:
//     w_t + u w_x + v w_y = nu lap(w),   lap(psi) = -w,
//     u = psi_y,  v = -psi_x.
// The velocity built from psi is divergence-free automatically. The price is
// the wall boundary condition for w, which comes from Thom's formula.
// ---------------------------------------------------------------------------
struct VorticityParams {
    int n = 32;               // cells per side (n + 1 nodes)
    double reynolds = 100.0;
    double lid_velocity = 1.0;
    double safety = 0.5;
    PoissonSolver stream_solver = PoissonSolver::SOR;
    double stream_tolerance = 1e-8;
};

class VorticityCavity2D {
  public:
    explicit VorticityCavity2D(const VorticityParams &params);

    double stable_dt() const;
    double step(double dt = 0.0);
    SteadyResult run_to_steady(double tolerance = 1e-5, double t_max = 60.0);

    Profile u_centreline() const;
    Profile v_centreline() const;

    const Field2D &streamfunction() const { return psi_; }
    const Field2D &vorticity() const { return w_; }
    double time() const { return t_; }

  private:
    void wall_vorticity();

    VorticityParams prm_;
    int n_;
    double h_, nu_, t_ = 0.0;
    Field2D psi_, w_;   // (n + 1) x (n + 1) nodes
    Field2D psi_in_;    // interior unknowns (n - 1) x (n - 1), warm start
};

} // namespace nscpu
