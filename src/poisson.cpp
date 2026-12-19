#include "nscpu/poisson.hpp"

#include "nscpu/config.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace nscpu {

namespace {

// The ghost value is ghost_factor * (value at the edge cell).
inline double ghost_factor(Boundary bc) {
    switch (bc) {
    case Boundary::Dirichlet:
        return -1.0;
    case Boundary::Neumann:
        return 1.0;
    case Boundary::DirichletNode:
        return 0.0;
    }
    return 0.0;
}

// For cell (i, j): the sum of its in-grid neighbours, and the diagonal
// coefficient (-4 plus the ghost contributions folded in).
inline void stencil(const Field2D &u, int i, int j, double g, double &nb,
                    double &diag) {
    const int nx = u.nx(), ny = u.ny();
    nb = 0.0;
    diag = -4.0;
    if (i > 0) {
        nb += u(i - 1, j);
    } else {
        diag += g;
    }
    if (i < nx - 1) {
        nb += u(i + 1, j);
    } else {
        diag += g;
    }
    if (j > 0) {
        nb += u(i, j - 1);
    } else {
        diag += g;
    }
    if (j < ny - 1) {
        nb += u(i, j + 1);
    } else {
        diag += g;
    }
}

// One red-black SOR sweep. Cells with (i + j) even are "red", odd "black".
// Every red cell only touches black neighbours, so all red cells can be
// updated at the same time (in parallel), then all black cells.
void sor_sweep(Field2D &u, const Field2D &f, double h, Boundary bc,
               double omega) {
    const double g = ghost_factor(bc);
    const double h2 = h * h;
    const int nx = u.nx(), ny = u.ny();
    for (int color = 0; color < 2; ++color) {
        NSCPU_OMP(omp parallel for)
        for (int j = 0; j < ny; ++j) {
            for (int i = (j + color) % 2; i < nx; i += 2) {
                double nb, diag;
                stencil(u, i, j, g, nb, diag);
                const double gs = (h2 * f(i, j) - nb) / diag;
                u(i, j) += omega * (gs - u(i, j));
            }
        }
    }
}

double rms_or_one(const Field2D &f) {
    const double r = rms(f);
    return r > 0.0 ? r : 1.0;
}

// For the Neumann problem lap(u) = f only has a solution if f has zero mean
// (what flows in must flow out), so we project f onto that space first.
Field2D compatible_rhs(const Field2D &f, Boundary bc) {
    Field2D out = f;
    if (bc == Boundary::Neumann) {
        remove_mean(out);
    }
    return out;
}

void finish(Field2D &u, Boundary bc) {
    if (bc == Boundary::Neumann) {
        remove_mean(u);
    }
}

} // namespace

void apply_laplacian(const Field2D &u, Field2D &out, double h, Boundary bc) {
    const double g = ghost_factor(bc);
    const double inv_h2 = 1.0 / (h * h);
    const int nx = u.nx(), ny = u.ny();
    if (out.nx() != nx || out.ny() != ny) {
        out = Field2D(nx, ny);
    }
    NSCPU_OMP(omp parallel for)
    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
            double nb, diag;
            stencil(u, i, j, g, nb, diag);
            out(i, j) = (nb + diag * u(i, j)) * inv_h2;
        }
    }
}

double relative_residual(const Field2D &u, const Field2D &f, double h,
                         Boundary bc) {
    const Field2D rhs = compatible_rhs(f, bc);
    Field2D lu;
    apply_laplacian(u, lu, h, bc);
    std::vector<double> r(rhs.size());
    for (std::size_t k = 0; k < r.size(); ++k) {
        r[k] = rhs.values()[k] - lu.values()[k];
    }
    return rms(r) / rms_or_one(rhs);
}

void remove_mean(Field2D &u) {
    const double mean = sum(u.values()) / static_cast<double>(u.size());
    for (double &x : u.values()) {
        x -= mean;
    }
}

double optimal_sor_omega(int nx, int ny) {
    const int n = std::max(nx, ny);
    return 2.0 / (1.0 + std::sin(pi / static_cast<double>(n)));
}

SolveStats solve_jacobi(Field2D &u, const Field2D &f_in, double h,
                        Boundary bc, const PoissonOptions &opt) {
    const Field2D f = compatible_rhs(f_in, bc);
    const double g = ghost_factor(bc);
    const double h2 = h * h;
    const int nx = u.nx(), ny = u.ny();
    const double w = opt.jacobi_weight;
    Field2D next(nx, ny);
    SolveStats st;
    for (int it = 1; it <= opt.max_iterations; ++it) {
        // Every new value depends only on old values: the update is
        // embarrassingly parallel, which is why GPUs love Jacobi.
        NSCPU_OMP(omp parallel for)
        for (int j = 0; j < ny; ++j) {
            for (int i = 0; i < nx; ++i) {
                double nb, diag;
                stencil(u, i, j, g, nb, diag);
                next(i, j) = u(i, j) + w * ((h2 * f(i, j) - nb) / diag - u(i, j));
            }
        }
        std::swap(u, next);
        if (bc == Boundary::Neumann) {
            remove_mean(u);
        }
        st.iterations = it;
        if (it % 10 == 0 || it == opt.max_iterations) {
            st.residual = relative_residual(u, f, h, bc);
            if (st.residual <= opt.tolerance) {
                st.converged = true;
                break;
            }
        }
    }
    finish(u, bc);
    return st;
}

SolveStats solve_gauss_seidel(Field2D &u, const Field2D &f_in, double h,
                              Boundary bc, const PoissonOptions &opt) {
    const Field2D f = compatible_rhs(f_in, bc);
    const double g = ghost_factor(bc);
    const double h2 = h * h;
    const int nx = u.nx(), ny = u.ny();
    SolveStats st;
    for (int it = 1; it <= opt.max_iterations; ++it) {
        // Lexicographic order: each update uses the neighbours already
        // updated in this sweep. Faster convergence than Jacobi, but every
        // cell waits for the one before it, so this loop cannot be split
        // across threads as written.
        for (int j = 0; j < ny; ++j) {
            for (int i = 0; i < nx; ++i) {
                double nb, diag;
                stencil(u, i, j, g, nb, diag);
                u(i, j) = (h2 * f(i, j) - nb) / diag;
            }
        }
        if (bc == Boundary::Neumann) {
            remove_mean(u);
        }
        st.iterations = it;
        if (it % 10 == 0 || it == opt.max_iterations) {
            st.residual = relative_residual(u, f, h, bc);
            if (st.residual <= opt.tolerance) {
                st.converged = true;
                break;
            }
        }
    }
    finish(u, bc);
    return st;
}

SolveStats solve_sor(Field2D &u, const Field2D &f_in, double h, Boundary bc,
                     const PoissonOptions &opt) {
    const Field2D f = compatible_rhs(f_in, bc);
    const double omega =
        opt.omega > 0.0 ? opt.omega : optimal_sor_omega(u.nx(), u.ny());
    SolveStats st;
    for (int it = 1; it <= opt.max_iterations; ++it) {
        sor_sweep(u, f, h, bc, omega);
        if (bc == Boundary::Neumann) {
            remove_mean(u);
        }
        st.iterations = it;
        if (it % 5 == 0 || it == opt.max_iterations) {
            st.residual = relative_residual(u, f, h, bc);
            if (st.residual <= opt.tolerance) {
                st.converged = true;
                break;
            }
        }
    }
    finish(u, bc);
    return st;
}

SolveStats solve_cg(Field2D &u, const Field2D &f_in, double h, Boundary bc,
                    const PoissonOptions &opt) {
    // CG needs a symmetric positive (semi-)definite matrix. lap is negative
    // definite, so we solve A u = b with A = -lap and b = -f.
    const Field2D f = compatible_rhs(f_in, bc);
    const int nx = u.nx(), ny = u.ny();
    const double fnorm = rms_or_one(f);
    const std::size_t n = u.size();

    Field2D lu(nx, ny), p(nx, ny), ap(nx, ny);
    apply_laplacian(u, lu, h, bc);
    std::vector<double> r(n);
    for (std::size_t k = 0; k < n; ++k) {
        r[k] = -f.values()[k] + lu.values()[k]; // b - A u
    }
    if (bc == Boundary::Neumann) {
        const double mean = sum(r) / static_cast<double>(n);
        for (double &x : r) {
            x -= mean;
        }
    }
    p.values() = r;
    double rr = dot(r, r);

    SolveStats st;
    st.residual = std::sqrt(rr / static_cast<double>(n)) / fnorm;
    if (st.residual <= opt.tolerance) {
        st.converged = true;
        finish(u, bc);
        return st;
    }
    for (int it = 1; it <= opt.max_iterations; ++it) {
        apply_laplacian(p, ap, h, bc);
        for (double &x : ap.values()) {
            x = -x; // A p = -lap(p)
        }
        const double pap = dot(p.values(), ap.values());
        if (pap <= 0.0) {
            break; // only happens once the residual is at round-off level
        }
        const double alpha = rr / pap;
        std::vector<double> &uv = u.values();
        const std::vector<double> &pv = p.values();
        const std::vector<double> &apv = ap.values();
        const long nl = static_cast<long>(n);
        NSCPU_OMP(omp parallel for)
        for (long k = 0; k < nl; ++k) {
            uv[k] += alpha * pv[k];
            r[k] -= alpha * apv[k];
        }
        if (bc == Boundary::Neumann) {
            const double mean = sum(r) / static_cast<double>(n);
            for (double &x : r) {
                x -= mean;
            }
        }
        const double rr_new = dot(r, r);
        st.iterations = it;
        st.residual = std::sqrt(rr_new / static_cast<double>(n)) / fnorm;
        if (st.residual <= opt.tolerance) {
            st.converged = true;
            break;
        }
        const double beta = rr_new / rr;
        rr = rr_new;
        std::vector<double> &pw = p.values();
        NSCPU_OMP(omp parallel for)
        for (long k = 0; k < nl; ++k) {
            pw[k] = r[k] + beta * pw[k];
        }
    }
    finish(u, bc);
    return st;
}

namespace {

struct Level {
    int nx, ny;
    double h;
};

// Restriction: each coarse cell gets the average of its 4 fine children.
Field2D restrict_full(const Field2D &fine) {
    const int nx = fine.nx() / 2, ny = fine.ny() / 2;
    Field2D coarse(nx, ny);
    NSCPU_OMP(omp parallel for)
    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
            coarse(i, j) = 0.25 * (fine(2 * i, 2 * j) + fine(2 * i + 1, 2 * j) +
                                   fine(2 * i, 2 * j + 1) +
                                   fine(2 * i + 1, 2 * j + 1));
        }
    }
    return coarse;
}

// Coarse value with the same ghost rule as the operator.
inline double coarse_at(const Field2D &e, int i, int j, double g) {
    double factor = 1.0;
    if (i < 0) {
        i = 0;
        factor *= g;
    } else if (i >= e.nx()) {
        i = e.nx() - 1;
        factor *= g;
    }
    if (j < 0) {
        j = 0;
        factor *= g;
    } else if (j >= e.ny()) {
        j = e.ny() - 1;
        factor *= g;
    }
    return factor * e(i, j);
}

// Prolongation: bilinear interpolation of the coarse correction to the fine
// cell centres (weights 9/16, 3/16, 3/16, 1/16), added to fine.
void prolong_add(const Field2D &coarse, Field2D &fine, double g) {
    const int nx = fine.nx(), ny = fine.ny();
    NSCPU_OMP(omp parallel for)
    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
            const int ci = i / 2, cj = j / 2;
            const int di = (i % 2 == 0) ? -1 : 1;
            const int dj = (j % 2 == 0) ? -1 : 1;
            fine(i, j) += 0.5625 * coarse(ci, cj) +
                          0.1875 * coarse_at(coarse, ci + di, cj, g) +
                          0.1875 * coarse_at(coarse, ci, cj + dj, g) +
                          0.0625 * coarse_at(coarse, ci + di, cj + dj, g);
        }
    }
}

void v_cycle(std::size_t level, const std::vector<Level> &levels, Field2D &u,
             const Field2D &f, Boundary bc, const PoissonOptions &opt) {
    const Level &L = levels[level];
    if (level + 1 == levels.size()) {
        // Coarsest grid: small enough to solve (almost) exactly.
        PoissonOptions exact;
        exact.tolerance = 1e-12;
        exact.max_iterations = 4 * L.nx * L.ny + 100;
        solve_cg(u, f, L.h, bc, exact);
        return;
    }
    for (int s = 0; s < opt.pre_smooth; ++s) {
        sor_sweep(u, f, L.h, bc, 1.0);
    }
    // Residual r = f - lap(u), moved to the coarse grid.
    Field2D lu;
    apply_laplacian(u, lu, L.h, bc);
    Field2D r(L.nx, L.ny);
    for (std::size_t k = 0; k < r.size(); ++k) {
        r.values()[k] = f.values()[k] - lu.values()[k];
    }
    const Field2D rc = restrict_full(r);
    // Solve lap(e) = r on the coarse grid (recursively), then correct u.
    Field2D ec(levels[level + 1].nx, levels[level + 1].ny);
    v_cycle(level + 1, levels, ec, rc, bc, opt);
    prolong_add(ec, u, ghost_factor(bc));
    for (int s = 0; s < opt.post_smooth; ++s) {
        sor_sweep(u, f, L.h, bc, 1.0);
    }
}

} // namespace

SolveStats solve_multigrid(Field2D &u, const Field2D &f_in, double h,
                           Boundary bc, const PoissonOptions &opt) {
    if (bc == Boundary::DirichletNode) {
        throw std::invalid_argument(
            "solve_multigrid: only cell-centred boundaries are supported");
    }
    const Field2D f = compatible_rhs(f_in, bc);
    std::vector<Level> levels{{u.nx(), u.ny(), h}};
    while (levels.back().nx % 2 == 0 && levels.back().ny % 2 == 0 &&
           std::min(levels.back().nx, levels.back().ny) > 4) {
        const Level &l = levels.back();
        levels.push_back({l.nx / 2, l.ny / 2, 2.0 * l.h});
    }
    SolveStats st;
    for (int it = 1; it <= opt.max_iterations; ++it) {
        v_cycle(0, levels, u, f, bc, opt);
        if (bc == Boundary::Neumann) {
            remove_mean(u);
        }
        st.iterations = it;
        st.residual = relative_residual(u, f, h, bc);
        if (st.residual <= opt.tolerance) {
            st.converged = true;
            break;
        }
    }
    finish(u, bc);
    return st;
}

SolveStats solve_poisson(PoissonSolver solver, Field2D &u, const Field2D &f,
                         double h, Boundary bc, const PoissonOptions &opt) {
    switch (solver) {
    case PoissonSolver::Jacobi:
        return solve_jacobi(u, f, h, bc, opt);
    case PoissonSolver::GaussSeidel:
        return solve_gauss_seidel(u, f, h, bc, opt);
    case PoissonSolver::SOR:
        return solve_sor(u, f, h, bc, opt);
    case PoissonSolver::CG:
        return solve_cg(u, f, h, bc, opt);
    case PoissonSolver::Multigrid:
        return solve_multigrid(u, f, h, bc, opt);
    }
    throw std::invalid_argument("solve_poisson: unknown solver");
}

const char *to_string(PoissonSolver solver) {
    switch (solver) {
    case PoissonSolver::Jacobi:
        return "jacobi";
    case PoissonSolver::GaussSeidel:
        return "gauss-seidel";
    case PoissonSolver::SOR:
        return "sor";
    case PoissonSolver::CG:
        return "cg";
    case PoissonSolver::Multigrid:
        return "multigrid";
    }
    return "?";
}

} // namespace nscpu
