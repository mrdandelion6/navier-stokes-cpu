#include "nscpu/spectral2d.hpp"

#include "nscpu/config.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <stdexcept>

namespace nscpu {

namespace {

std::vector<cplx> to_complex(const Field2D &f) {
    std::vector<cplx> out(f.size());
    for (std::size_t k = 0; k < f.size(); ++k) {
        out[k] = cplx(f.values()[k], 0.0);
    }
    return out;
}

Field2D real_part(const std::vector<cplx> &a, int n) {
    Field2D out(n, n);
    for (std::size_t k = 0; k < a.size(); ++k) {
        out.values()[k] = a[k].real();
    }
    return out;
}

} // namespace

SpectralSolver2D::SpectralSolver2D(int n, double nu, bool dealias)
    : n_(n), nu_(nu), dealias_(dealias) {
    if (!is_power_of_two(static_cast<std::size_t>(n)) || n < 4) {
        throw std::invalid_argument("SpectralSolver2D: n must be a power of 2");
    }
    const std::size_t size = static_cast<std::size_t>(n) * n;
    w_hat_.assign(size, cplx(0.0, 0.0));
    kx_.resize(size);
    ky_.resize(size);
    k2_.resize(size);
    mask_.resize(size);
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i) {
            const std::size_t idx = static_cast<std::size_t>(i) +
                                    static_cast<std::size_t>(n) * j;
            const int kx = wavenumber(i, n), ky = wavenumber(j, n);
            // The Nyquist mode (k = -n/2) has no partner +n/2, so its
            // derivative is not real-valued: set it to zero.
            kx_[idx] = (i == n / 2) ? 0.0 : kx;
            ky_[idx] = (j == n / 2) ? 0.0 : ky;
            k2_[idx] = static_cast<double>(kx * kx + ky * ky);
            const bool keep = !dealias_ || (3 * std::abs(kx) < n &&
                                            3 * std::abs(ky) < n);
            mask_[idx] = keep ? 1.0 : 0.0;
        }
    }
}

double SpectralSolver2D::dx() const { return 2.0 * pi / n_; }

void SpectralSolver2D::set_vorticity(const Field2D &w) {
    if (w.nx() != n_ || w.ny() != n_) {
        throw std::invalid_argument("set_vorticity: wrong grid size");
    }
    w_hat_ = to_complex(w);
    fft2d(w_hat_, n_, n_);
    t_ = 0.0;
}

Field2D SpectralSolver2D::vorticity() const {
    std::vector<cplx> w = w_hat_;
    fft2d(w, n_, n_, true);
    return real_part(w, n_);
}

void SpectralSolver2D::velocity(Field2D &u, Field2D &v) const {
    const std::size_t size = w_hat_.size();
    std::vector<cplx> uh(size), vh(size);
    const cplx I(0.0, 1.0);
    for (std::size_t k = 0; k < size; ++k) {
        const cplx psi = k2_[k] > 0.0 ? w_hat_[k] / k2_[k] : cplx(0.0, 0.0);
        uh[k] = I * ky_[k] * psi;  // u =  dpsi/dy
        vh[k] = -I * kx_[k] * psi; // v = -dpsi/dx
    }
    fft2d(uh, n_, n_, true);
    fft2d(vh, n_, n_, true);
    u = real_part(uh, n_);
    v = real_part(vh, n_);
}

std::vector<cplx> SpectralSolver2D::rhs(const std::vector<cplx> &w_hat) const {
    const std::size_t size = w_hat.size();
    const cplx I(0.0, 1.0);
    std::vector<cplx> uh(size), vh(size), wxh(size), wyh(size);
    for (std::size_t k = 0; k < size; ++k) {
        const cplx psi = k2_[k] > 0.0 ? w_hat[k] / k2_[k] : cplx(0.0, 0.0);
        uh[k] = I * ky_[k] * psi;
        vh[k] = -I * kx_[k] * psi;
        wxh[k] = I * kx_[k] * w_hat[k];
        wyh[k] = I * ky_[k] * w_hat[k];
    }
    fft2d(uh, n_, n_, true);
    fft2d(vh, n_, n_, true);
    fft2d(wxh, n_, n_, true);
    fft2d(wyh, n_, n_, true);
    // Nonlinear term in physical space: N = -(u w_x + v w_y).
    std::vector<cplx> nl(size);
    for (std::size_t k = 0; k < size; ++k) {
        nl[k] = cplx(-(uh[k].real() * wxh[k].real() +
                       vh[k].real() * wyh[k].real()),
                     0.0);
    }
    fft2d(nl, n_, n_);
    std::vector<cplx> out(size);
    for (std::size_t k = 0; k < size; ++k) {
        out[k] = mask_[k] * nl[k] - nu_ * k2_[k] * w_hat[k];
    }
    return out;
}

void SpectralSolver2D::step(double dt) {
    const std::size_t size = w_hat_.size();
    std::vector<cplx> tmp(size);
    const std::vector<cplx> k1 = rhs(w_hat_);
    for (std::size_t k = 0; k < size; ++k) {
        tmp[k] = w_hat_[k] + 0.5 * dt * k1[k];
    }
    const std::vector<cplx> k2 = rhs(tmp);
    for (std::size_t k = 0; k < size; ++k) {
        tmp[k] = w_hat_[k] + 0.5 * dt * k2[k];
    }
    const std::vector<cplx> k3 = rhs(tmp);
    for (std::size_t k = 0; k < size; ++k) {
        tmp[k] = w_hat_[k] + dt * k3[k];
    }
    const std::vector<cplx> k4 = rhs(tmp);
    for (std::size_t k = 0; k < size; ++k) {
        w_hat_[k] += dt / 6.0 * (k1[k] + 2.0 * k2[k] + 2.0 * k3[k] + k4[k]);
    }
    t_ += dt;
}

double SpectralSolver2D::stable_dt(double cfl) const {
    Field2D u, v;
    velocity(u, v);
    const double umax = std::max(max_abs(u), max_abs(v));
    const double h = dx();
    double dt = umax > 0.0 ? cfl * h / umax : 1e30;
    // RK4 is stable for the diffusive part when nu k_max^2 dt < ~2.78.
    const double kmax = n_ / 2.0;
    if (nu_ > 0.0) {
        dt = std::min(dt, 2.5 / (nu_ * 2.0 * kmax * kmax));
    }
    return dt;
}

int SpectralSolver2D::run_until(double t_end, double dt_max, double cfl) {
    int steps = 0;
    while (t_ < t_end - 1e-14) {
        const double dt =
            std::min({dt_max, stable_dt(cfl), t_end - t_});
        step(dt);
        ++steps;
    }
    return steps;
}

double SpectralSolver2D::kinetic_energy() const {
    Field2D u, v;
    velocity(u, v);
    double e = 0.0;
    for (std::size_t k = 0; k < u.size(); ++k) {
        e += u.values()[k] * u.values()[k] + v.values()[k] * v.values()[k];
    }
    return 0.5 * e / static_cast<double>(u.size());
}

double SpectralSolver2D::enstrophy() const {
    const Field2D w = vorticity();
    return 0.5 * dot(w.values(), w.values()) / static_cast<double>(w.size());
}

} // namespace nscpu
