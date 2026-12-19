#pragma once

#include "nscpu/limiters.hpp"

#include <vector>

namespace nscpu {

// Linear advection  u_t + a u_x = 0  on a periodic 1D grid of cells, written
// in finite-volume form: u[i] is the average of u over cell i, and each step
// moves "mass" between neighbouring cells through their shared face. This is
// the (u . grad) u term of Navier-Stokes with the velocity frozen.
enum class AdvectionScheme {
    Upwind,       // 1st order, very diffusive, monotone
    LaxFriedrichs, // 1st order, even more diffusive
    LaxWendroff,  // 2nd order, oscillates near jumps
    MUSCL,        // 2nd order with a slope limiter, plus SSP-RK3 in time
};

// The Courant number c = a dt / dx. Every scheme here needs |c| <= 1.
double courant_number(double a, double dx, double dt);

// Advance u by one step. `limiter` is only used by MUSCL.
void advection1d_step(std::vector<double> &u, double a, double dx, double dt,
                      AdvectionScheme scheme,
                      Limiter limiter = Limiter::VanLeer);

void advection1d_run(std::vector<double> &u, double a, double dx, double dt,
                     int steps, AdvectionScheme scheme,
                     Limiter limiter = Limiter::VanLeer);

} // namespace nscpu
