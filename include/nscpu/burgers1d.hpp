#pragma once

#include "nscpu/limiters.hpp"

#include <vector>

namespace nscpu {

// The inviscid Burgers equation  u_t + (u^2 / 2)_x = 0  on a periodic grid of
// cells. It is the simplest equation with the nonlinear self-advection of
// Navier-Stokes, and the simplest one where smooth data turns into a shock in
// finite time. Written in conservative finite-volume form, so the total of u
// is conserved exactly and shocks move at the right speed.
enum class BurgersFlux {
    Godunov, // exact Riemann solution at each face (least diffusive)
    Rusanov, // local Lax-Friedrichs: simple, robust, more diffusive
};

// Largest stable time step for CFL number `cfl` (<= 1, or <= 0.5 with MUSCL
// to be safe): dt = cfl * dx / max |u|.
double burgers_stable_dt(const std::vector<double> &u, double dx, double cfl);

// Advance u by one step. Limiter::None gives the first-order scheme with a
// forward Euler step; any other limiter gives MUSCL with SSP-RK3.
void burgers1d_step(std::vector<double> &u, double dx, double dt,
                    BurgersFlux flux, Limiter limiter = Limiter::None);

// Advance to time t_end with adaptive steps; returns the number of steps.
int burgers1d_run(std::vector<double> &u, double dx, double t_end, double cfl,
                  BurgersFlux flux, Limiter limiter = Limiter::None);

// The numerical fluxes, exposed for testing.
double godunov_flux_burgers(double left, double right);
double rusanov_flux_burgers(double left, double right);

} // namespace nscpu
