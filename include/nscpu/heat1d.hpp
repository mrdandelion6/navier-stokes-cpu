#pragma once

#include <vector>

namespace nscpu {

// The 1D heat (diffusion) equation  u_t = alpha u_xx  on a uniform grid of
// nodes x_0 .. x_N with fixed (Dirichlet) values at both ends. The vector u
// holds all N + 1 nodes; u.front() and u.back() are the boundary values and
// are never changed.
//
// This is the viscous term of Navier-Stokes on its own, and the simplest
// place to see the difference between explicit and implicit time stepping.
enum class HeatScheme {
    FTCS,          // forward Euler in time, central in space (explicit)
    BTCS,          // backward Euler in time, central in space (implicit)
    CrankNicolson, // trapezoidal rule in time (implicit, 2nd order)
};

// The diffusion number r = alpha dt / dx^2. FTCS is stable only for r <= 1/2.
double diffusion_number(double alpha, double dx, double dt);

// Advance u by one step of size dt.
void heat1d_step(std::vector<double> &u, double alpha, double dx, double dt,
                 HeatScheme scheme);

// Advance u by `steps` steps.
void heat1d_run(std::vector<double> &u, double alpha, double dx, double dt,
                int steps, HeatScheme scheme);

} // namespace nscpu
