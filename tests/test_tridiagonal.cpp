#include "nscpu/tridiagonal.hpp"
#include "test.hpp"

#include <random>

using namespace nscpu;

TEST_CASE("Thomas algorithm solves a small known system") {
    // [ 2 -1  0 ] [1]   [0]
    // [-1  2 -1 ] [2] = [0]
    // [ 0 -1  2 ] [3]   [4]
    const std::vector<double> x =
        solve_tridiagonal({0, -1, -1}, {2, 2, 2}, {-1, -1, 0}, {0, 0, 4});
    CHECK_NEAR(x[0], 1.0, 1e-14);
    CHECK_NEAR(x[1], 2.0, 1e-14);
    CHECK_NEAR(x[2], 3.0, 1e-14);
}

TEST_CASE("Thomas algorithm: residual of a random diagonally dominant system") {
    std::mt19937 rng(42);
    std::uniform_real_distribution<double> dist(-1.0, 1.0);
    const std::size_t n = 500;
    std::vector<double> a(n), b(n), c(n), d(n);
    for (std::size_t i = 0; i < n; ++i) {
        a[i] = dist(rng);
        c[i] = dist(rng);
        b[i] = 2.5 + dist(rng); // |b| > |a| + |c|
        d[i] = dist(rng);
    }
    const std::vector<double> x = solve_tridiagonal(a, b, c, d);
    double worst = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        double lhs = b[i] * x[i];
        if (i > 0) {
            lhs += a[i] * x[i - 1];
        }
        if (i + 1 < n) {
            lhs += c[i] * x[i + 1];
        }
        worst = std::max(worst, std::abs(lhs - d[i]));
    }
    CHECK_LT(worst, 1e-12);
}
