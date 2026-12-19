# Numerical Methods for Navier-Stokes on the CPU

**author:** faisal shaik (@mrdandelion6)

a collection of numerical methods for the incompressible navier-stokes equations , written from scratch in c++17 and parallelized on the cpu with openmp. every method is tested against an exact solution or a published reference , and every one is explained step by step in the notes.

this started as a cpu counterpart to my [quantum & classical cfd](https://github.com/mrdandelion6/quantum-fluid-dynamics) work , where the classical solver was written in cuda. here everything runs on an ordinary multi-core cpu , and the notes compare each method with how it would run on a gpu.

## the notes

[`docs/notes.tex`](docs/notes.tex) explains every method in order , starting from 1d model equations and building up to full 2d and 3d flow solvers. it's meant to be read sequentially:

1. the equations , and splitting them into model problems
2. discretization basics (finite differences , order of accuracy , von neumann stability)
3. diffusion: ftcs , btcs , crank-nicolson , the thomas algorithm
4. advection: upwind , lax-friedrichs , lax-wendroff , muscl with slope limiters , ssp-rk3
5. burgers' equation: shocks , godunov and rusanov fluxes
6. the poisson equation: jacobi , gauss-seidel , red-black sor , conjugate gradients , multigrid
7. the projection method on a staggered (mac) grid , validated on the lid-driven cavity
8. the vorticity-streamfunction formulation
9. stable fluids in 3d , a port of my cuda solver (and three bugs found in it)
10. the fft and pseudo-spectral methods
11. the lattice boltzmann method (d2q9)
12. cpus vs gpus

compile it with `latexmk -pdf notes.tex` from inside `docs/`.

## building

needs a c++17 compiler and cmake 3.16+. openmp is optional.

```bash
cmake -S . -B build
cmake --build build -j
cd build && ctest --output-on-failure
```

`-DNSCPU_OPENMP=OFF` gives a serial build (all tests pass both ways). the full test suite takes about 20 seconds on 4 threads.

## what's tested

| method                            | test                                                                          |
| --------------------------------- | ----------------------------------------------------------------------------- |
| heat equation schemes             | observed orders of accuracy , ftcs instability above r = 1/2                  |
| advection schemes                 | orders of accuracy , conservation , no new extrema with tvd limiters          |
| burgers                           | rankine-hugoniot shock speed , transonic rarefaction fan                      |
| poisson solvers                   | all boundary types , second-order convergence , iteration counts match theory |
| fft                               | against the o(n²) dft , parseval , exact spectral derivatives                 |
| pseudo-spectral                   | taylor-green decay to 1e-9 , energy conservation , rk4 order                  |
| projection and vorticity cavities | ghia et al. (1982) at re = 100 , agreement with each other                    |
| lattice boltzmann                 | poiseuille parabola , taylor-green decay , exact mass conservation            |
| stable fluids 3d                  | divergence removal , energy decay , thread-count independence                 |

## example programs

all of them take `key=value` arguments and write images (ppm) , profiles (csv) and fields (vtk , for paraview) to `out=DIR`.

```bash
./build/solvers_bench sizes=32,64,128,256
./build/cavity n=64 solver=multigrid
./build/cavity method=vorticity n=64
./build/lbm case=cavity n=96
./build/spectral n=256 t=8
./build/stable_fluids n=48 steps=100
./build/schemes1d
```

## layout

```
include/nscpu/   headers (one per method, plus field.hpp and config.hpp)
src/             implementations
tests/           one test program per method, with a tiny test framework
apps/            example programs
docs/            the notes (latex) and references
```

## license

mit , see [`LICENSE`](LICENSE).
