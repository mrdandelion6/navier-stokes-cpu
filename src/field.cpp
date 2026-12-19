#include "nscpu/field.hpp"

#include "nscpu/config.hpp"

#include <algorithm>
#include <cmath>

#if defined(_OPENMP)
#include <omp.h>
#endif

namespace nscpu {

int max_threads() {
#if defined(_OPENMP)
    return omp_get_max_threads();
#else
    return 1;
#endif
}

void set_threads(int n) {
#if defined(_OPENMP)
    omp_set_num_threads(n);
#else
    (void)n;
#endif
}

double max_abs(const std::vector<double> &v) {
    double m = 0.0;
    const long n = static_cast<long>(v.size());
    NSCPU_OMP(omp parallel for reduction(max : m))
    for (long i = 0; i < n; ++i) {
        m = std::max(m, std::abs(v[i]));
    }
    return m;
}

double sum(const std::vector<double> &v) {
    double s = 0.0;
    const long n = static_cast<long>(v.size());
    NSCPU_OMP(omp parallel for reduction(+ : s))
    for (long i = 0; i < n; ++i) {
        s += v[i];
    }
    return s;
}

double dot(const std::vector<double> &a, const std::vector<double> &b) {
    double s = 0.0;
    const long n = static_cast<long>(a.size());
    NSCPU_OMP(omp parallel for reduction(+ : s))
    for (long i = 0; i < n; ++i) {
        s += a[i] * b[i];
    }
    return s;
}

double rms(const std::vector<double> &v) {
    if (v.empty()) {
        return 0.0;
    }
    return std::sqrt(dot(v, v) / static_cast<double>(v.size()));
}

} // namespace nscpu
