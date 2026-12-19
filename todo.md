# todo

milestone ideas for the next stages of the project. each one is meant to be a few hours
or more of work, with its own tests and a short section in the notes.

## viewing results

- [ ] **local web viewer.** a small local server (python or C++) plus a browser page that
      loads the `.vtk` / `.ppm` output and shows velocity, vorticity, pressure and streamlines,
      with a time slider for runs that save several frames.
- [ ] **live runs in the viewer.** start a solver from the page (pick method, grid size, Re),
      stream frames to the browser as it runs, and plot residuals and divergence over time.
- [ ] **validation page.** one page that reruns every Ghia / Taylor–Green / analytic check and
      shows error vs grid size on log-log plots with the fitted order.

## solvers

- [ ] **3D MAC-grid projection.** a staggered 3D solver to replace the collocated stable fluids
      grid, so the divergence actually goes to round-off. validate on a 3D lid-driven cavity.
- [ ] **multigrid-preconditioned CG.** use one V-cycle as the preconditioner, compare
      iterations and time with plain CG and plain multigrid, and handle the Neumann null space.
- [ ] **multigrid inside the projection solver.** swap the pressure solve in the cavity and 3D
      solvers for multigrid and measure how much of the runtime that saves.
- [ ] **higher-order time stepping for the projection method.** Adams–Bashforth / Crank–Nicolson
      and a second-order pressure correction (incremental projection), with a time
      convergence test.
- [ ] **higher Reynolds numbers.** run the cavity at Re = 400, 1000, 3200 against the other
      columns of Ghia's tables, which needs finer grids and better advection (QUICK or a
      TVD scheme on the MAC grid).
- [ ] **WENO5 for advection and Burgers.** add a fifth-order WENO reconstruction next to
      MUSCL and compare orders and shock sharpness.
- [ ] **LBM extensions.** MRT or TRT collision for stability at low viscosity, Zou–He
      velocity and pressure boundaries, and flow past a cylinder with drag and lift and
      the Strouhal number checked against published values.
- [ ] **backward-facing step / channel flow.** inflow and outflow boundary conditions on the
      MAC grid, with reattachment length checked against reference data.
- [ ] **immersed boundaries.** a simple direct-forcing immersed boundary method for obstacles
      in the projection solver, tested against the LBM cylinder.
- [ ] **turbulence in the spectral solver.** forced 2D turbulence, energy and enstrophy
      spectra, and a comparison with the expected k^-3 range.

## performance

- [ ] **benchmark suite.** one program that times every solver at several sizes and thread
      counts and writes a table, plus a strong-scaling plot per method.
- [ ] **SIMD.** vectorize the Jacobi / red-black / LBM inner loops (compiler hints first,
      then intrinsics) and measure against the roofline numbers in the notes.
- [ ] **cache blocking.** tile the 3D stencils and LBM streaming and measure the effect on
      large grids.
- [ ] **float vs double.** template the solvers on the scalar type and measure the speed and
      accuracy difference, to back up the CPU vs GPU section of the notes.

## notes

- [ ] add a section for each new method, in the same style as the existing ones, with the
      measured numbers from the tests.
