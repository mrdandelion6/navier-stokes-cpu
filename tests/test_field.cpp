#include "nscpu/config.hpp"
#include "nscpu/field.hpp"
#include "test.hpp"

using namespace nscpu;

TEST_CASE("Field2D is stored row by row with i fastest") {
    Field2D f(3, 2);
    f(2, 1) = 7.0;
    CHECK(f.index(2, 1) == 5);
    CHECK(f.values()[5] == 7.0);
    CHECK(f.size() == 6);
}

TEST_CASE("Field3D index is i + nx (j + ny k)") {
    Field3D f(4, 3, 2);
    CHECK(f.index(1, 2, 1) == 1 + 4 * (2 + 3 * 1));
    f(3, 2, 1) = -2.5;
    CHECK(f.values().back() == -2.5);
}

TEST_CASE("reductions") {
    std::vector<double> v{3.0, -4.0, 0.0, 1.0};
    CHECK_NEAR(max_abs(v), 4.0, 0.0);
    CHECK_NEAR(sum(v), 0.0, 1e-15);
    CHECK_NEAR(dot(v, v), 26.0, 1e-15);
    CHECK_NEAR(rms(v), std::sqrt(26.0 / 4.0), 1e-15);
}

TEST_CASE("reductions agree between 1 thread and all threads") {
    std::vector<double> v(100000);
    for (std::size_t k = 0; k < v.size(); ++k) {
        v[k] = std::sin(0.001 * static_cast<double>(k));
    }
    const int threads = max_threads();
    set_threads(1);
    const double s1 = sum(v), m1 = max_abs(v);
    set_threads(threads);
    const double sn = sum(v), mn = max_abs(v);
    CHECK_NEAR(s1, sn, 1e-9); // summation order differs, so not bit-exact
    CHECK(m1 == mn);          // max is exact in any order
}
