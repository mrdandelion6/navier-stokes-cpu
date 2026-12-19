#include "nscpu/stable_fluids3d.hpp"

#include "nscpu/config.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace nscpu {

namespace {

// Trilinear interpolation of f at the fractional grid position (x, y, z).
double trilinear(const Field3D &f, double x, double y, double z) {
    const int i0 = static_cast<int>(x), j0 = static_cast<int>(y),
              k0 = static_cast<int>(z);
    const int i1 = i0 + 1, j1 = j0 + 1, k1 = k0 + 1;
    const double sx = x - i0, sy = y - j0, sz = z - k0;
    const double tx = 1.0 - sx, ty = 1.0 - sy, tz = 1.0 - sz;
    return tz * (ty * (tx * f(i0, j0, k0) + sx * f(i1, j0, k0)) +
                 sy * (tx * f(i0, j1, k0) + sx * f(i1, j1, k0))) +
           sz * (ty * (tx * f(i0, j0, k1) + sx * f(i1, j0, k1)) +
                 sy * (tx * f(i0, j1, k1) + sx * f(i1, j1, k1)));
}

inline double neighbour_sum(const Field3D &f, int i, int j, int k) {
    return f(i - 1, j, k) + f(i + 1, j, k) + f(i, j - 1, k) + f(i, j + 1, k) +
           f(i, j, k - 1) + f(i, j, k + 1);
}

} // namespace

StableFluids3D::StableFluids3D(const StableFluidsParams &params)
    : prm_(params) {
    if (prm_.nx < 4 || prm_.ny < 4 || prm_.nz < 4) {
        throw std::invalid_argument("StableFluids3D: grid too small");
    }
    reset();
}

void StableFluids3D::reset() {
    const int nx = prm_.nx, ny = prm_.ny, nz = prm_.nz;
    for (Field3D *f : {&u_, &v_, &w_, &u0_, &v0_, &w0_, &p_, &div_}) {
        *f = Field3D(nx, ny, nz);
    }
    t_ = 0.0;
}

void StableFluids3D::add_source() {
    // Same jet as addSourceKernel in the CUDA code: upward velocity with a
    // little swirl, in a Gaussian blob centred over the floor.
    const int nx = prm_.nx, ny = prm_.ny, nz = prm_.nz;
    const double dx = prm_.dx, dt = prm_.dt;
    const double cx = nx * dx * 0.5, cy = ny * dx * 0.5;
    NSCPU_OMP(omp parallel for)
    for (int k = 0; k < nz / 4; ++k) {
        for (int j = 0; j < ny; ++j) {
            for (int i = 0; i < nx; ++i) {
                const double x = i * dx - cx, y = j * dx - cy;
                const double r = std::sqrt(x * x + y * y);
                if (r < 0.4) {
                    const double strength = 0.15 * std::exp(-r * r / 0.1) * dt;
                    w_(i, j, k) += strength;
                    u_(i, j, k) += -y * strength * 0.5;
                    v_(i, j, k) += x * strength * 0.5;
                }
            }
        }
    }
}

void StableFluids3D::advect() {
    const int nx = prm_.nx, ny = prm_.ny, nz = prm_.nz;
    const double c = prm_.dt / prm_.dx;
    u0_ = u_;
    v0_ = v_;
    w0_ = w_;
    // Semi-Lagrangian: the value arriving at cell (i, j, k) is whatever was
    // at the departure point x - u dt one step ago. Every cell reads from
    // the old fields only, so all cells can be done at once.
    NSCPU_OMP(omp parallel for collapse(2))
    for (int k = 1; k < nz - 1; ++k) {
        for (int j = 1; j < ny - 1; ++j) {
            for (int i = 1; i < nx - 1; ++i) {
                double x = i - c * u0_(i, j, k);
                double y = j - c * v0_(i, j, k);
                double z = k - c * w0_(i, j, k);
                x = std::clamp(x, 0.5, nx - 1.5);
                y = std::clamp(y, 0.5, ny - 1.5);
                z = std::clamp(z, 0.5, nz - 1.5);
                u_(i, j, k) = trilinear(u0_, x, y, z);
                v_(i, j, k) = trilinear(v0_, x, y, z);
                w_(i, j, k) = trilinear(w0_, x, y, z);
            }
        }
    }
    apply_walls();
}

void StableFluids3D::relax_diffusion(Field3D &x, const Field3D &x0,
                                     double alpha) {
    // Solve (1 + 6 alpha) x - alpha sum(neighbours of x) = x0.
    const int nx = prm_.nx, ny = prm_.ny, nz = prm_.nz;
    const double rbeta = 1.0 / (1.0 + 6.0 * alpha);
    if (prm_.relaxation == Relaxation::Jacobi) {
        Field3D next = x;
        for (int it = 0; it < prm_.diffusion_iterations; ++it) {
            NSCPU_OMP(omp parallel for collapse(2))
            for (int k = 1; k < nz - 1; ++k) {
                for (int j = 1; j < ny - 1; ++j) {
                    for (int i = 1; i < nx - 1; ++i) {
                        next(i, j, k) =
                            (x0(i, j, k) + alpha * neighbour_sum(x, i, j, k)) *
                            rbeta;
                    }
                }
            }
            std::swap(x, next);
        }
    } else {
        for (int it = 0; it < prm_.diffusion_iterations; ++it) {
            for (int color = 0; color < 2; ++color) {
                NSCPU_OMP(omp parallel for collapse(2))
                for (int k = 1; k < nz - 1; ++k) {
                    for (int j = 1; j < ny - 1; ++j) {
                        for (int i = 1 + (j + k + 1 + color) % 2; i < nx - 1;
                             i += 2) {
                            x(i, j, k) = (x0(i, j, k) +
                                          alpha * neighbour_sum(x, i, j, k)) *
                                         rbeta;
                        }
                    }
                }
            }
        }
    }
}

void StableFluids3D::diffuse() {
    const double alpha = prm_.dt * prm_.nu / (prm_.dx * prm_.dx);
    u0_ = u_;
    v0_ = v_;
    w0_ = w_;
    relax_diffusion(u_, u0_, alpha);
    relax_diffusion(v_, v0_, alpha);
    relax_diffusion(w_, w0_, alpha);
    apply_walls();
}

void StableFluids3D::pressure_neumann(Field3D &p) const {
    // dp/dn = 0: copy the first interior layer onto each boundary layer.
    const int nx = prm_.nx, ny = prm_.ny, nz = prm_.nz;
    for (int k = 0; k < nz; ++k) {
        for (int j = 0; j < ny; ++j) {
            p(0, j, k) = p(1, j, k);
            p(nx - 1, j, k) = p(nx - 2, j, k);
        }
    }
    for (int k = 0; k < nz; ++k) {
        for (int i = 0; i < nx; ++i) {
            p(i, 0, k) = p(i, 1, k);
            p(i, ny - 1, k) = p(i, ny - 2, k);
        }
    }
    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
            p(i, j, 0) = p(i, j, 1);
            p(i, j, nz - 1) = p(i, j, nz - 2);
        }
    }
}

void StableFluids3D::project() {
    const int nx = prm_.nx, ny = prm_.ny, nz = prm_.nz;
    const double h = prm_.dx;
    // Right-hand side, scaled as in Stam's paper:  div_ = -h^2 div(u), so the
    // pressure update below is  p = (div_ + sum(neighbours)) / 6.
    div_.fill(0.0);
    NSCPU_OMP(omp parallel for collapse(2))
    for (int k = 1; k < nz - 1; ++k) {
        for (int j = 1; j < ny - 1; ++j) {
            for (int i = 1; i < nx - 1; ++i) {
                div_(i, j, k) =
                    -0.5 * h *
                    (u_(i + 1, j, k) - u_(i - 1, j, k) + v_(i, j + 1, k) -
                     v_(i, j - 1, k) + w_(i, j, k + 1) - w_(i, j, k - 1));
            }
        }
    }
    p_.fill(0.0);
    if (prm_.relaxation == Relaxation::Jacobi) {
        Field3D next = p_;
        for (int it = 0; it < prm_.pressure_iterations; ++it) {
            NSCPU_OMP(omp parallel for collapse(2))
            for (int k = 1; k < nz - 1; ++k) {
                for (int j = 1; j < ny - 1; ++j) {
                    for (int i = 1; i < nx - 1; ++i) {
                        next(i, j, k) =
                            (div_(i, j, k) + neighbour_sum(p_, i, j, k)) / 6.0;
                    }
                }
            }
            std::swap(p_, next);
            pressure_neumann(p_);
        }
    } else {
        for (int it = 0; it < prm_.pressure_iterations; ++it) {
            for (int color = 0; color < 2; ++color) {
                NSCPU_OMP(omp parallel for collapse(2))
                for (int k = 1; k < nz - 1; ++k) {
                    for (int j = 1; j < ny - 1; ++j) {
                        for (int i = 1 + (j + k + 1 + color) % 2; i < nx - 1;
                             i += 2) {
                            p_(i, j, k) = (div_(i, j, k) +
                                           neighbour_sum(p_, i, j, k)) /
                                          6.0;
                        }
                    }
                }
            }
            pressure_neumann(p_);
        }
    }
    // Subtract the (central-difference) pressure gradient.
    NSCPU_OMP(omp parallel for collapse(2))
    for (int k = 1; k < nz - 1; ++k) {
        for (int j = 1; j < ny - 1; ++j) {
            for (int i = 1; i < nx - 1; ++i) {
                u_(i, j, k) -= 0.5 * (p_(i + 1, j, k) - p_(i - 1, j, k)) / h;
                v_(i, j, k) -= 0.5 * (p_(i, j + 1, k) - p_(i, j - 1, k)) / h;
                w_(i, j, k) -= 0.5 * (p_(i, j, k + 1) - p_(i, j, k - 1)) / h;
            }
        }
    }
    apply_walls();
}

void StableFluids3D::apply_walls() {
    const int nx = prm_.nx, ny = prm_.ny, nz = prm_.nz;
    for (Field3D *f : {&u_, &v_, &w_}) {
        Field3D &a = *f;
        for (int k = 0; k < nz; ++k) {
            for (int j = 0; j < ny; ++j) {
                a(0, j, k) = 0.0;
                a(nx - 1, j, k) = 0.0;
            }
        }
        for (int k = 0; k < nz; ++k) {
            for (int i = 0; i < nx; ++i) {
                a(i, 0, k) = 0.0;
                a(i, ny - 1, k) = 0.0;
            }
        }
        for (int j = 0; j < ny; ++j) {
            for (int i = 0; i < nx; ++i) {
                a(i, j, 0) = 0.0;
                a(i, j, nz - 1) = 0.0;
            }
        }
    }
}

void StableFluids3D::step() {
    if (prm_.source) {
        add_source();
    }
    advect();
    diffuse();
    project();
    t_ += prm_.dt;
}

double StableFluids3D::max_divergence() const {
    const int nx = prm_.nx, ny = prm_.ny, nz = prm_.nz;
    const double h = prm_.dx;
    double m = 0.0;
    NSCPU_OMP(omp parallel for collapse(2) reduction(max : m))
    for (int k = 1; k < nz - 1; ++k) {
        for (int j = 1; j < ny - 1; ++j) {
            for (int i = 1; i < nx - 1; ++i) {
                const double d =
                    0.5 / h *
                    (u_(i + 1, j, k) - u_(i - 1, j, k) + v_(i, j + 1, k) -
                     v_(i, j - 1, k) + w_(i, j, k + 1) - w_(i, j, k - 1));
                m = std::max(m, std::abs(d));
            }
        }
    }
    return m;
}

double StableFluids3D::rms_divergence() const {
    const int nx = prm_.nx, ny = prm_.ny, nz = prm_.nz;
    const double h = prm_.dx;
    double s = 0.0;
    NSCPU_OMP(omp parallel for collapse(2) reduction(+ : s))
    for (int k = 1; k < nz - 1; ++k) {
        for (int j = 1; j < ny - 1; ++j) {
            for (int i = 1; i < nx - 1; ++i) {
                const double d =
                    0.5 / h *
                    (u_(i + 1, j, k) - u_(i - 1, j, k) + v_(i, j + 1, k) -
                     v_(i, j - 1, k) + w_(i, j, k + 1) - w_(i, j, k - 1));
                s += d * d;
            }
        }
    }
    const double cells = static_cast<double>(nx - 2) * (ny - 2) * (nz - 2);
    return std::sqrt(s / cells);
}

double StableFluids3D::kinetic_energy() const {
    double e = 0.0;
    const long n = static_cast<long>(u_.size());
    const double *u = u_.data(), *v = v_.data(), *w = w_.data();
    NSCPU_OMP(omp parallel for reduction(+ : e))
    for (long k = 0; k < n; ++k) {
        e += 0.5 * (u[k] * u[k] + v[k] * v[k] + w[k] * w[k]);
    }
    return e;
}

} // namespace nscpu
