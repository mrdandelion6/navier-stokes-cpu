#pragma once

#include "nscpu/fft.hpp"
#include "nscpu/field.hpp"

#include <vector>

namespace nscpu {

// Pseudo-spectral solver for 2D incompressible Navier-Stokes on the periodic
// box [0, 2 pi)^2, in vorticity form:
//
//     w_t + u . grad(w) = nu lap(w),     w = dv/dx - du/dy,
//     lap(psi) = -w,   u = dpsi/dy,   v = -dpsi/dx.
//
// Derivatives are exact multiplications by i k in Fourier space; the product
// u . grad(w) is formed in physical space ("pseudo"-spectral) and the top
// third of the modes is zeroed afterwards (the 2/3 rule) so that aliasing
// errors cannot feed back into the resolved modes. The velocity is
// divergence-free by construction: no pressure solve is needed at all.
// Time stepping is classical RK4.
class SpectralSolver2D {
  public:
    // n x n grid (n a power of two), kinematic viscosity nu.
    SpectralSolver2D(int n, double nu, bool dealias = true);

    void set_vorticity(const Field2D &w);
    Field2D vorticity() const;
    void velocity(Field2D &u, Field2D &v) const;

    void step(double dt);
    // Advance to time `t_end` with steps no bigger than dt_max (and limited
    // by `cfl`); returns the number of steps taken.
    int run_until(double t_end, double dt_max, double cfl = 0.5);

    double stable_dt(double cfl) const;
    double kinetic_energy() const; // mean of (u^2 + v^2) / 2
    double enstrophy() const;      // mean of w^2 / 2

    int n() const { return n_; }
    double dx() const;
    double time() const { return t_; }
    double nu() const { return nu_; }

  private:
    std::vector<cplx> rhs(const std::vector<cplx> &w_hat) const;

    int n_;
    double nu_;
    bool dealias_;
    double t_ = 0.0;
    std::vector<cplx> w_hat_;
    std::vector<double> kx_, ky_; // derivative wavenumbers (0 at Nyquist)
    std::vector<double> k2_;      // |k|^2
    std::vector<double> mask_;    // 1 for kept modes, 0 for dealiased ones
};

} // namespace nscpu
