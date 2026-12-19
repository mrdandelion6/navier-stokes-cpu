#include "nscpu/tridiagonal.hpp"

#include <cstddef>
#include <stdexcept>

namespace nscpu {

std::vector<double> solve_tridiagonal(const std::vector<double> &a,
                                      const std::vector<double> &b,
                                      const std::vector<double> &c,
                                      const std::vector<double> &d) {
    const std::size_t n = b.size();
    if (a.size() != n || c.size() != n || d.size() != n) {
        throw std::invalid_argument("solve_tridiagonal: size mismatch");
    }
    if (n == 0) {
        return {};
    }

    // Forward sweep: eliminate the sub-diagonal, storing the modified
    // super-diagonal (cp) and right-hand side (dp).
    std::vector<double> cp(n), dp(n);
    cp[0] = c[0] / b[0];
    dp[0] = d[0] / b[0];
    for (std::size_t i = 1; i < n; ++i) {
        const double denom = b[i] - a[i] * cp[i - 1];
        cp[i] = c[i] / denom;
        dp[i] = (d[i] - a[i] * dp[i - 1]) / denom;
    }

    // Back substitution.
    std::vector<double> x(n);
    x[n - 1] = dp[n - 1];
    for (std::size_t i = n - 1; i-- > 0;) {
        x[i] = dp[i] - cp[i] * x[i + 1];
    }
    return x;
}

} // namespace nscpu
