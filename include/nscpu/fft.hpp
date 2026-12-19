#pragma once

#include <complex>
#include <vector>

namespace nscpu {

using cplx = std::complex<double>;

bool is_power_of_two(std::size_t n);

// In-place iterative radix-2 Cooley-Tukey FFT. n must be a power of two.
//   forward:  X[k] = sum_j x[j] exp(-2 pi i j k / n)
//   inverse:  x[j] = (1/n) sum_k X[k] exp(+2 pi i j k / n)
// so fft followed by its inverse returns the input.
void fft(std::vector<cplx> &a, bool inverse = false);

// Plain O(n^2) DFT with the same conventions (used to test fft).
std::vector<cplx> dft(const std::vector<cplx> &a, bool inverse = false);

// 2D FFT of an nx-by-ny array stored row by row (index i + nx * j): FFT every
// row, then every column. Both sizes must be powers of two.
void fft2d(std::vector<cplx> &a, int nx, int ny, bool inverse = false);

// The integer wavenumber of index i on a periodic grid of n points:
// 0, 1, ..., n/2 - 1, -n/2, ..., -1.
int wavenumber(int i, int n);

} // namespace nscpu
