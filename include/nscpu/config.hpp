#pragma once

// NSCPU_OMP(...) expands to an OpenMP pragma when the library is built with
// OpenMP, and to nothing otherwise. This keeps every loop readable as plain
// serial C++ while still letting the compiler spread it over all CPU cores.
//
//     NSCPU_OMP(omp parallel for)
//     for (int j = 0; j < ny; ++j) { ... }
//
// It is the CPU counterpart of launching a CUDA kernel over a grid of
// threads: on the GPU every cell gets its own thread, on the CPU each core
// gets a contiguous chunk of rows.
#if defined(_OPENMP)
#define NSCPU_PRAGMA(x) _Pragma(#x)
#define NSCPU_OMP(x) NSCPU_PRAGMA(x)
#else
#define NSCPU_OMP(x)
#endif

namespace nscpu {

// Number of threads OpenMP will use (1 when built without OpenMP).
int max_threads();

// Set the number of threads (ignored without OpenMP).
void set_threads(int n);

constexpr double pi = 3.14159265358979323846;

} // namespace nscpu
