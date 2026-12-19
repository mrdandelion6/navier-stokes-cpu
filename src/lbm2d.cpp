#include "nscpu/lbm2d.hpp"

#include "nscpu/config.hpp"

#include <stdexcept>

namespace nscpu {

//                                    0  1  2   3   4  5   6   7   8
const std::array<int, 9> LatticeBoltzmann2D::ex = {0, 1, 0, -1, 0, 1, -1, -1, 1};
const std::array<int, 9> LatticeBoltzmann2D::ey = {0, 0, 1, 0, -1, 1, 1, -1, -1};
const std::array<int, 9> LatticeBoltzmann2D::opposite = {0, 3, 4, 1, 2,
                                                         7, 8, 5, 6};
const std::array<double, 9> LatticeBoltzmann2D::weight = {
    4.0 / 9.0,  1.0 / 9.0,  1.0 / 9.0,  1.0 / 9.0, 1.0 / 9.0,
    1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0};

LatticeBoltzmann2D::LatticeBoltzmann2D(int nx, int ny, double tau)
    : nx_(nx), ny_(ny), cells_(static_cast<std::size_t>(nx) * ny), tau_(tau),
      f_(Q * cells_), f_post_(Q * cells_) {
    if (tau <= 0.5) {
        throw std::invalid_argument("LatticeBoltzmann2D: tau must be > 1/2");
    }
    initialize_uniform(1.0, 0.0, 0.0);
}

void LatticeBoltzmann2D::set_walls(bool walls_x, bool walls_y, double lid_u) {
    walls_x_ = walls_x;
    walls_y_ = walls_y;
    lid_u_ = lid_u;
}

void LatticeBoltzmann2D::set_body_force(double fx, double fy) {
    fx_ = fx;
    fy_ = fy;
}

double LatticeBoltzmann2D::equilibrium(int q, double rho, double u, double v) {
    // Second-order expansion of the Maxwell-Boltzmann distribution, with the
    // lattice speed of sound c_s^2 = 1/3.
    const double eu = ex[q] * u + ey[q] * v;
    const double uu = u * u + v * v;
    return weight[q] * rho * (1.0 + 3.0 * eu + 4.5 * eu * eu - 1.5 * uu);
}

void LatticeBoltzmann2D::initialize(const Field2D &rho, const Field2D &u,
                                    const Field2D &v) {
    for (int j = 0; j < ny_; ++j) {
        for (int i = 0; i < nx_; ++i) {
            for (int q = 0; q < Q; ++q) {
                f_[at(q, i, j)] = equilibrium(q, rho(i, j), u(i, j), v(i, j));
            }
        }
    }
    steps_ = 0;
}

void LatticeBoltzmann2D::initialize_uniform(double rho, double u, double v) {
    initialize(Field2D(nx_, ny_, rho), Field2D(nx_, ny_, u),
               Field2D(nx_, ny_, v));
}

void LatticeBoltzmann2D::step() {
    const double omega = 1.0 / tau_;
    const double force_factor = 1.0 - 0.5 * omega;

    // 1. Collision (with Guo forcing). Every node is independent.
    NSCPU_OMP(omp parallel for)
    for (int j = 0; j < ny_; ++j) {
        for (int i = 0; i < nx_; ++i) {
            double rho = 0.0, mx = 0.0, my = 0.0;
            for (int q = 0; q < Q; ++q) {
                const double fq = f_[at(q, i, j)];
                rho += fq;
                mx += fq * ex[q];
                my += fq * ey[q];
            }
            const double u = (mx + 0.5 * fx_) / rho;
            const double v = (my + 0.5 * fy_) / rho;
            for (int q = 0; q < Q; ++q) {
                const double eu = ex[q] * u + ey[q] * v;
                const double source =
                    force_factor * weight[q] *
                    ((3.0 * (ex[q] - u) + 9.0 * eu * ex[q]) * fx_ +
                     (3.0 * (ey[q] - v) + 9.0 * eu * ey[q]) * fy_);
                const std::size_t k = at(q, i, j);
                f_post_[k] = f_[k] - omega * (f_[k] - equilibrium(q, rho, u, v)) +
                             source;
            }
        }
    }

    // 2. Streaming (push). Each post-collision value moves to exactly one
    //    destination, so this is also safe to run in parallel.
    NSCPU_OMP(omp parallel for)
    for (int j = 0; j < ny_; ++j) {
        for (int i = 0; i < nx_; ++i) {
            double rho_here = 0.0;
            if (walls_y_ && lid_u_ != 0.0 && j == ny_ - 1) {
                for (int q = 0; q < Q; ++q) {
                    rho_here += f_post_[at(q, i, j)];
                }
            }
            for (int q = 0; q < Q; ++q) {
                int ti = i + ex[q], tj = j + ey[q];
                bool hit = false, hit_lid = false;
                if (ti < 0 || ti >= nx_) {
                    if (walls_x_) {
                        hit = true;
                    } else {
                        ti = (ti + nx_) % nx_;
                    }
                }
                if (tj < 0 || tj >= ny_) {
                    if (walls_y_) {
                        hit = true;
                        hit_lid = tj >= ny_;
                    } else {
                        tj = (tj + ny_) % ny_;
                    }
                }
                const double value = f_post_[at(q, i, j)];
                if (hit) {
                    // Halfway bounce-back: the population comes back to the
                    // node it left, reversed. A moving lid hands it momentum.
                    double corr = 0.0;
                    if (hit_lid && lid_u_ != 0.0) {
                        corr = 6.0 * weight[q] * rho_here * (ex[q] * lid_u_);
                    }
                    f_[at(opposite[q], i, j)] = value - corr;
                } else {
                    f_[at(q, ti, tj)] = value;
                }
            }
        }
    }
    ++steps_;
}

void LatticeBoltzmann2D::run(int steps) {
    for (int s = 0; s < steps; ++s) {
        step();
    }
}

void LatticeBoltzmann2D::macroscopic(Field2D &rho, Field2D &u,
                                     Field2D &v) const {
    rho = Field2D(nx_, ny_);
    u = Field2D(nx_, ny_);
    v = Field2D(nx_, ny_);
    for (int j = 0; j < ny_; ++j) {
        for (int i = 0; i < nx_; ++i) {
            double r = 0.0, mx = 0.0, my = 0.0;
            for (int q = 0; q < Q; ++q) {
                const double fq = f_[at(q, i, j)];
                r += fq;
                mx += fq * ex[q];
                my += fq * ey[q];
            }
            rho(i, j) = r;
            u(i, j) = (mx + 0.5 * fx_) / r;
            v(i, j) = (my + 0.5 * fy_) / r;
        }
    }
}

double LatticeBoltzmann2D::total_mass() const { return sum(f_); }

} // namespace nscpu
