#pragma once

#include "nscpu/field.hpp"

#include <array>
#include <vector>

namespace nscpu {

// D2Q9 lattice Boltzmann method with the BGK collision operator.
//
// Instead of velocity and pressure, each lattice node stores 9 numbers f_q:
// how many particles are moving with each of the 9 discrete velocities e_q
// (rest, 4 axis neighbours, 4 diagonal neighbours). One step is
//   1. collide: relax every f_q towards its local equilibrium with time
//      constant tau (purely local, no neighbours needed);
//   2. stream:  move every f_q one node along e_q.
// Density and velocity are moments: rho = sum f_q, rho u = sum f_q e_q.
// For small Mach numbers this reproduces incompressible Navier-Stokes with
// kinematic viscosity nu = (tau - 1/2) / 3 (in lattice units: dx = dt = 1).
//
// Walls use halfway bounce-back (the wall sits half a node outside the
// grid), with Ladd's momentum correction for a moving wall. A uniform body
// force is added with Guo's forcing scheme.
class LatticeBoltzmann2D {
  public:
    static constexpr int Q = 9;
    static const std::array<int, Q> ex, ey, opposite;
    static const std::array<double, Q> weight;

    LatticeBoltzmann2D(int nx, int ny, double tau);

    // Solid walls on the left/right (x) and/or bottom/top (y) edges; any edge
    // without a wall is periodic. The top wall may slide at speed `lid_u`.
    void set_walls(bool walls_x, bool walls_y, double lid_u = 0.0);
    void set_body_force(double fx, double fy);

    // Start from equilibrium with the given density and velocity fields.
    void initialize(const Field2D &rho, const Field2D &u, const Field2D &v);
    void initialize_uniform(double rho, double u, double v);

    void step();
    void run(int steps);

    void macroscopic(Field2D &rho, Field2D &u, Field2D &v) const;
    double total_mass() const;
    double viscosity() const { return (tau_ - 0.5) / 3.0; }
    int nx() const { return nx_; }
    int ny() const { return ny_; }
    long steps() const { return steps_; }

    static double equilibrium(int q, double rho, double u, double v);

  private:
    std::size_t at(int q, int i, int j) const {
        return static_cast<std::size_t>(q) * cells_ + static_cast<std::size_t>(i) +
               static_cast<std::size_t>(nx_) * static_cast<std::size_t>(j);
    }

    int nx_, ny_;
    std::size_t cells_;
    double tau_;
    bool walls_x_ = false, walls_y_ = false;
    double lid_u_ = 0.0;
    double fx_ = 0.0, fy_ = 0.0;
    long steps_ = 0;
    std::vector<double> f_, f_post_; // structure of arrays: f[q][cell]
};

} // namespace nscpu
