#pragma once

#include "nscpu/field.hpp"

namespace nscpu {

// CPU port of the CUDA solver from the original quantum-fluid-dynamics repo:
// Jos Stam's "stable fluids" method on a collocated 3D grid.
//
// Each step (operator splitting):
//   0. add a swirling upward jet near the floor (as in the CUDA demo)
//   1. advect   - semi-Lagrangian: trace each cell back along the velocity
//                 and interpolate (unconditionally stable)
//   2. diffuse  - implicit viscosity (I - nu dt lap) u* = u, solved
//                 iteratively (unconditionally stable)
//   3. project  - solve lap(p) = div(u) and subtract grad(p)
//   4. walls    - no-slip: every boundary cell has zero velocity
//
// Differences from the CUDA version (see the notes for why):
//   * double precision instead of float;
//   * the Jacobi diffusion reads from one buffer and writes to another (the
//     CUDA kernel read and wrote the same buffer from different threads);
//   * the pressure solve keeps the divergence in its own array (the CUDA
//     code reused d_p for both, so the right-hand side changed every
//     iteration);
//   * a red-black Gauss-Seidel option, which converges twice as fast as
//     Jacobi per sweep and needs no second buffer.
enum class Relaxation { Jacobi, RedBlackGaussSeidel };

struct StableFluidsParams {
    int nx = 32, ny = 32, nz = 32;
    double dx = 1.0 / 32.0;
    double dt = 0.01;
    double nu = 1e-4;
    int diffusion_iterations = 20;
    int pressure_iterations = 30;
    Relaxation relaxation = Relaxation::Jacobi;
    bool source = true; // the jet from the CUDA demo
};

class StableFluids3D {
  public:
    explicit StableFluids3D(const StableFluidsParams &params);

    void step();
    void reset();

    // The individual stages, public so they can be tested on their own.
    void add_source();
    void advect();
    void diffuse();
    void project();
    void apply_walls();

    // Central-difference divergence over the interior cells.
    double max_divergence() const;
    double rms_divergence() const;
    double kinetic_energy() const; // sum over cells of |u|^2 / 2

    Field3D &u() { return u_; }
    Field3D &v() { return v_; }
    Field3D &w() { return w_; }
    const Field3D &u() const { return u_; }
    const Field3D &v() const { return v_; }
    const Field3D &w() const { return w_; }
    const Field3D &pressure() const { return p_; }
    const StableFluidsParams &params() const { return prm_; }
    double time() const { return t_; }

  private:
    void relax_diffusion(Field3D &x, const Field3D &x0, double alpha);
    void pressure_neumann(Field3D &p) const;

    StableFluidsParams prm_;
    Field3D u_, v_, w_;
    Field3D u0_, v0_, w0_; // scratch buffers
    Field3D p_, div_;
    double t_ = 0.0;
};

} // namespace nscpu
