#include "nscpu/cavity.hpp"

#include "nscpu/config.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace nscpu {

double interpolate(const Profile &profile, double x) {
    if (profile.empty()) {
        throw std::invalid_argument("interpolate: empty profile");
    }
    if (x <= profile.front().first) {
        return profile.front().second;
    }
    for (std::size_t k = 1; k < profile.size(); ++k) {
        if (x <= profile[k].first) {
            const auto &[x0, y0] = profile[k - 1];
            const auto &[x1, y1] = profile[k];
            const double s = (x - x0) / (x1 - x0);
            return y0 + s * (y1 - y0);
        }
    }
    return profile.back().second;
}

const Profile &ghia_re100_u() {
    static const Profile data = {
        {0.0000, 0.00000},  {0.0547, -0.03717}, {0.0625, -0.04192},
        {0.0703, -0.04775}, {0.1016, -0.06434}, {0.1719, -0.10150},
        {0.2813, -0.15662}, {0.4531, -0.21090}, {0.5000, -0.20581},
        {0.6172, -0.13641}, {0.7344, 0.00332},  {0.8516, 0.23151},
        {0.9531, 0.68717},  {0.9609, 0.73722},  {0.9688, 0.78871},
        {0.9766, 0.84123},  {1.0000, 1.00000}};
    return data;
}

const Profile &ghia_re100_v() {
    static const Profile data = {
        {0.0000, 0.00000},  {0.0625, 0.09233},  {0.0703, 0.10091},
        {0.0781, 0.10890},  {0.0938, 0.12317},  {0.1563, 0.16077},
        {0.2266, 0.17507},  {0.2344, 0.17527},  {0.5000, 0.05454},
        {0.8047, -0.24533}, {0.8594, -0.22445}, {0.9063, -0.16914},
        {0.9453, -0.10313}, {0.9531, -0.08864}, {0.9609, -0.07391},
        {0.9688, -0.05906}, {1.0000, 0.00000}};
    return data;
}

// ===========================================================================
// Projection method on the MAC grid
//
// Storage (n cells per side, h = 1 / n, cell (i, j) for i, j = 1 .. n):
//   u(i, j): i = 0 .. n     (face x = i h),       j = 0 .. n + 1  (ghosts 0, n+1)
//   v(i, j): i = 0 .. n + 1 (ghosts 0, n+1),      j = 0 .. n      (face y = j h)
//   p(i, j): cell centre, stored at p_(i - 1, j - 1)
// ===========================================================================

ProjectionCavity2D::ProjectionCavity2D(const CavityParams &params)
    : prm_(params), n_(params.n), h_(1.0 / params.n),
      nu_(params.lid_velocity * 1.0 / params.reynolds),
      u_(params.n + 1, params.n + 2), v_(params.n + 2, params.n + 1),
      f_(params.n + 1, params.n + 2), g_(params.n + 2, params.n + 1),
      p_(params.n, params.n), rhs_(params.n, params.n) {
    if (n_ < 4) {
        throw std::invalid_argument("ProjectionCavity2D: n must be >= 4");
    }
    apply_boundary();
}

void ProjectionCavity2D::apply_boundary() {
    const int n = n_;
    const double U = prm_.lid_velocity;
    // Left and right walls: u lives on the wall, so set it directly; v lives
    // half a cell away, so set the ghost to make the wall average zero.
    for (int j = 0; j <= n + 1; ++j) {
        u_(0, j) = 0.0;
        u_(n, j) = 0.0;
    }
    for (int j = 0; j <= n; ++j) {
        v_(0, j) = -v_(1, j);
        v_(n + 1, j) = -v_(n, j);
    }
    // Bottom and top walls: v on the wall, u through ghosts. On the lid the
    // average of u across the wall must be U: (u_ghost + u_inside) / 2 = U.
    for (int i = 0; i <= n + 1; ++i) {
        v_(i, 0) = 0.0;
        v_(i, n) = 0.0;
    }
    for (int i = 0; i <= n; ++i) {
        u_(i, 0) = -u_(i, 1);
        u_(i, n + 1) = 2.0 * U - u_(i, n);
    }
}

double ProjectionCavity2D::stable_dt() const {
    const double umax = std::max(max_abs(u_), prm_.lid_velocity);
    const double vmax = std::max(max_abs(v_), 1e-12);
    const double viscous = h_ * h_ / (4.0 * nu_);
    return prm_.safety * std::min({viscous, h_ / umax, h_ / vmax});
}

double ProjectionCavity2D::step(double dt) {
    if (dt <= 0.0) {
        dt = stable_dt();
    }
    const int n = n_;
    const double h = h_, nu = nu_, gam = prm_.donor_cell;
    const Field2D &u = u_;
    const Field2D &v = v_;

    // 1. Predictor: F and G are u and v advanced by everything except the
    //    pressure. The donor-cell terms (scaled by gam) add upwinding.
    NSCPU_OMP(omp parallel for)
    for (int j = 1; j <= n; ++j) {
        for (int i = 1; i <= n - 1; ++i) {
            const double lap = (u(i + 1, j) - 2.0 * u(i, j) + u(i - 1, j) +
                                u(i, j + 1) - 2.0 * u(i, j) + u(i, j - 1)) /
                               (h * h);
            const double ue = 0.5 * (u(i, j) + u(i + 1, j));
            const double uw = 0.5 * (u(i - 1, j) + u(i, j));
            const double du2dx =
                (ue * ue - uw * uw) / h +
                gam / h *
                    (std::abs(ue) * 0.5 * (u(i, j) - u(i + 1, j)) -
                     std::abs(uw) * 0.5 * (u(i - 1, j) - u(i, j)));
            const double vn = 0.5 * (v(i, j) + v(i + 1, j));
            const double vs = 0.5 * (v(i, j - 1) + v(i + 1, j - 1));
            const double duvdy =
                (vn * 0.5 * (u(i, j) + u(i, j + 1)) -
                 vs * 0.5 * (u(i, j - 1) + u(i, j))) /
                    h +
                gam / h *
                    (std::abs(vn) * 0.5 * (u(i, j) - u(i, j + 1)) -
                     std::abs(vs) * 0.5 * (u(i, j - 1) - u(i, j)));
            f_(i, j) = u(i, j) + dt * (nu * lap - du2dx - duvdy);
        }
    }
    NSCPU_OMP(omp parallel for)
    for (int j = 1; j <= n - 1; ++j) {
        for (int i = 1; i <= n; ++i) {
            const double lap = (v(i + 1, j) - 2.0 * v(i, j) + v(i - 1, j) +
                                v(i, j + 1) - 2.0 * v(i, j) + v(i, j - 1)) /
                               (h * h);
            const double ue = 0.5 * (u(i, j) + u(i, j + 1));
            const double uw = 0.5 * (u(i - 1, j) + u(i - 1, j + 1));
            const double duvdx =
                (ue * 0.5 * (v(i, j) + v(i + 1, j)) -
                 uw * 0.5 * (v(i - 1, j) + v(i, j))) /
                    h +
                gam / h *
                    (std::abs(ue) * 0.5 * (v(i, j) - v(i + 1, j)) -
                     std::abs(uw) * 0.5 * (v(i - 1, j) - v(i, j)));
            const double vn = 0.5 * (v(i, j) + v(i, j + 1));
            const double vs = 0.5 * (v(i, j - 1) + v(i, j));
            const double dv2dy =
                (vn * vn - vs * vs) / h +
                gam / h *
                    (std::abs(vn) * 0.5 * (v(i, j) - v(i, j + 1)) -
                     std::abs(vs) * 0.5 * (v(i, j - 1) - v(i, j)));
            g_(i, j) = v(i, j) + dt * (nu * lap - duvdx - dv2dy);
        }
    }
    for (int j = 1; j <= n; ++j) {
        f_(0, j) = u(0, j);
        f_(n, j) = u(n, j);
    }
    for (int i = 1; i <= n; ++i) {
        g_(i, 0) = v(i, 0);
        g_(i, n) = v(i, n);
    }

    // 2. Pressure Poisson equation lap(p) = div(F, G) / dt. Because F = u on
    //    the walls, the wall condition for p is dp/dn = 0 (Neumann).
    NSCPU_OMP(omp parallel for)
    for (int j = 1; j <= n; ++j) {
        for (int i = 1; i <= n; ++i) {
            rhs_(i - 1, j - 1) = ((f_(i, j) - f_(i - 1, j)) +
                                  (g_(i, j) - g_(i, j - 1))) /
                                 (h * dt);
        }
    }
    PoissonOptions opt;
    opt.tolerance = prm_.pressure_tolerance;
    opt.max_iterations = 100000;
    last_solve_ =
        solve_poisson(prm_.pressure_solver, p_, rhs_, h, Boundary::Neumann, opt);

    // 3. Projection: subtract the pressure gradient.
    NSCPU_OMP(omp parallel for)
    for (int j = 1; j <= n; ++j) {
        for (int i = 1; i <= n - 1; ++i) {
            u_(i, j) = f_(i, j) - dt / h * (p_(i, j - 1) - p_(i - 1, j - 1));
        }
    }
    NSCPU_OMP(omp parallel for)
    for (int j = 1; j <= n - 1; ++j) {
        for (int i = 1; i <= n; ++i) {
            v_(i, j) = g_(i, j) - dt / h * (p_(i - 1, j) - p_(i - 1, j - 1));
        }
    }
    apply_boundary();
    t_ += dt;
    return dt;
}

SteadyResult ProjectionCavity2D::run_to_steady(double tolerance,
                                               double t_max) {
    SteadyResult res;
    while (t_ < t_max) {
        const Field2D u_old = u_, v_old = v_;
        const double dt = step();
        double change = 0.0;
        for (std::size_t k = 0; k < u_.size(); ++k) {
            change = std::max(change, std::abs(u_.values()[k] - u_old.values()[k]));
        }
        for (std::size_t k = 0; k < v_.size(); ++k) {
            change = std::max(change, std::abs(v_.values()[k] - v_old.values()[k]));
        }
        ++res.steps;
        res.change = change / dt;
        if (res.change < tolerance) {
            res.converged = true;
            break;
        }
    }
    res.time = t_;
    return res;
}

Profile ProjectionCavity2D::u_centreline() const {
    Profile out{{0.0, 0.0}};
    const int n = n_;
    for (int j = 1; j <= n; ++j) {
        const double value =
            (n % 2 == 0) ? u_(n / 2, j)
                         : 0.5 * (u_((n - 1) / 2, j) + u_((n + 1) / 2, j));
        out.emplace_back((j - 0.5) * h_, value);
    }
    out.emplace_back(1.0, prm_.lid_velocity);
    return out;
}

Profile ProjectionCavity2D::v_centreline() const {
    Profile out{{0.0, 0.0}};
    const int n = n_;
    for (int i = 1; i <= n; ++i) {
        const double value =
            (n % 2 == 0) ? v_(i, n / 2)
                         : 0.5 * (v_(i, (n - 1) / 2) + v_(i, (n + 1) / 2));
        out.emplace_back((i - 0.5) * h_, value);
    }
    out.emplace_back(1.0, 0.0);
    return out;
}

double ProjectionCavity2D::max_divergence() const {
    double m = 0.0;
    for (int j = 1; j <= n_; ++j) {
        for (int i = 1; i <= n_; ++i) {
            const double div =
                (u_(i, j) - u_(i - 1, j) + v_(i, j) - v_(i, j - 1)) / h_;
            m = std::max(m, std::abs(div));
        }
    }
    return m;
}

void ProjectionCavity2D::cell_velocity(Field2D &u, Field2D &v) const {
    u = Field2D(n_, n_);
    v = Field2D(n_, n_);
    for (int j = 1; j <= n_; ++j) {
        for (int i = 1; i <= n_; ++i) {
            u(i - 1, j - 1) = 0.5 * (u_(i - 1, j) + u_(i, j));
            v(i - 1, j - 1) = 0.5 * (v_(i, j - 1) + v_(i, j));
        }
    }
}

// ===========================================================================
// Vorticity-streamfunction on nodes (i, j) = 0 .. n, x = i h, y = j h.
// ===========================================================================

VorticityCavity2D::VorticityCavity2D(const VorticityParams &params)
    : prm_(params), n_(params.n), h_(1.0 / params.n),
      nu_(params.lid_velocity * 1.0 / params.reynolds),
      psi_(params.n + 1, params.n + 1), w_(params.n + 1, params.n + 1),
      psi_in_(params.n - 1, params.n - 1) {
    if (n_ < 4) {
        throw std::invalid_argument("VorticityCavity2D: n must be >= 4");
    }
    wall_vorticity();
}

void VorticityCavity2D::wall_vorticity() {
    // Thom's formula: Taylor-expand psi from the wall (where psi = 0 and the
    // wall-normal derivative of psi is the wall's tangential velocity) one
    // node inwards and solve for w = -lap(psi) at the wall.
    const int n = n_;
    const double h2 = h_ * h_;
    const double U = prm_.lid_velocity;
    for (int i = 0; i <= n; ++i) {
        w_(i, 0) = -2.0 * psi_(i, 1) / h2;
        w_(i, n) = -2.0 * psi_(i, n - 1) / h2 - 2.0 * U / h_;
    }
    for (int j = 1; j < n; ++j) {
        w_(0, j) = -2.0 * psi_(1, j) / h2;
        w_(n, j) = -2.0 * psi_(n - 1, j) / h2;
    }
}

double VorticityCavity2D::stable_dt() const {
    double umax = prm_.lid_velocity, vmax = 0.0;
    for (int j = 1; j < n_; ++j) {
        for (int i = 1; i < n_; ++i) {
            umax = std::max(umax, std::abs(psi_(i, j + 1) - psi_(i, j - 1)) /
                                      (2.0 * h_));
            vmax = std::max(vmax, std::abs(psi_(i + 1, j) - psi_(i - 1, j)) /
                                      (2.0 * h_));
        }
    }
    // Forward Euler with central differences for advection-diffusion is
    // stable for dt <= h^2 / (4 nu) and dt <= 2 nu / |u|^2.
    const double viscous = h_ * h_ / (4.0 * nu_);
    const double cell = 2.0 * nu_ / (umax * umax + vmax * vmax);
    return prm_.safety * std::min(viscous, cell);
}

double VorticityCavity2D::step(double dt) {
    if (dt <= 0.0) {
        dt = stable_dt();
    }
    const int n = n_;
    const double h = h_, nu = nu_;
    wall_vorticity();

    // Vorticity transport, explicit in time, central in space.
    Field2D w_new = w_;
    NSCPU_OMP(omp parallel for)
    for (int j = 1; j < n; ++j) {
        for (int i = 1; i < n; ++i) {
            const double u = (psi_(i, j + 1) - psi_(i, j - 1)) / (2.0 * h);
            const double v = -(psi_(i + 1, j) - psi_(i - 1, j)) / (2.0 * h);
            const double wx = (w_(i + 1, j) - w_(i - 1, j)) / (2.0 * h);
            const double wy = (w_(i, j + 1) - w_(i, j - 1)) / (2.0 * h);
            const double lap = (w_(i + 1, j) + w_(i - 1, j) + w_(i, j + 1) +
                                w_(i, j - 1) - 4.0 * w_(i, j)) /
                               (h * h);
            w_new(i, j) = w_(i, j) + dt * (-u * wx - v * wy + nu * lap);
        }
    }
    w_ = std::move(w_new);

    // Streamfunction: lap(psi) = -w on the interior nodes, psi = 0 on walls.
    Field2D rhs(n - 1, n - 1);
    for (int j = 1; j < n; ++j) {
        for (int i = 1; i < n; ++i) {
            rhs(i - 1, j - 1) = -w_(i, j);
        }
    }
    PoissonOptions opt;
    opt.tolerance = prm_.stream_tolerance;
    opt.max_iterations = 100000;
    solve_poisson(prm_.stream_solver, psi_in_, rhs, h, Boundary::DirichletNode,
                  opt);
    for (int j = 1; j < n; ++j) {
        for (int i = 1; i < n; ++i) {
            psi_(i, j) = psi_in_(i - 1, j - 1);
        }
    }
    t_ += dt;
    return dt;
}

SteadyResult VorticityCavity2D::run_to_steady(double tolerance, double t_max) {
    SteadyResult res;
    while (t_ < t_max) {
        const Field2D w_old = w_;
        const double dt = step();
        double change = 0.0;
        for (int j = 1; j < n_; ++j) {
            for (int i = 1; i < n_; ++i) {
                change = std::max(change, std::abs(w_(i, j) - w_old(i, j)));
            }
        }
        ++res.steps;
        res.change = change / dt;
        if (res.change < tolerance) {
            res.converged = true;
            break;
        }
    }
    res.time = t_;
    return res;
}

Profile VorticityCavity2D::u_centreline() const {
    // Needs a node on x = 0.5, i.e. n even.
    const int i = n_ / 2;
    Profile out{{0.0, 0.0}};
    for (int j = 1; j < n_; ++j) {
        out.emplace_back(j * h_,
                         (psi_(i, j + 1) - psi_(i, j - 1)) / (2.0 * h_));
    }
    out.emplace_back(1.0, prm_.lid_velocity);
    return out;
}

Profile VorticityCavity2D::v_centreline() const {
    const int j = n_ / 2;
    Profile out{{0.0, 0.0}};
    for (int i = 1; i < n_; ++i) {
        out.emplace_back(i * h_,
                         -(psi_(i + 1, j) - psi_(i - 1, j)) / (2.0 * h_));
    }
    out.emplace_back(1.0, 0.0);
    return out;
}

} // namespace nscpu
