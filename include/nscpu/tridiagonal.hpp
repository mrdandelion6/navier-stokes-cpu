#pragma once

#include <vector>

namespace nscpu {

// Solves the tridiagonal system
//
//     a[i] x[i-1] + b[i] x[i] + c[i] x[i+1] = d[i],   i = 0 .. n-1
//
// with the Thomas algorithm (Gaussian elimination without pivoting, O(n)).
// a[0] and c[n-1] are ignored. Stable when the matrix is diagonally dominant,
// which is the case for every implicit diffusion matrix in this library.
//
// This is an inherently sequential recurrence: x[i] needs x[i+1]. On a GPU
// you would use cyclic reduction or solve many independent systems at once
// (one per thread); on a CPU the plain loop is already optimal.
std::vector<double> solve_tridiagonal(const std::vector<double> &a,
                                      const std::vector<double> &b,
                                      const std::vector<double> &c,
                                      const std::vector<double> &d);

} // namespace nscpu
