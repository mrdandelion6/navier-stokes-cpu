#include "nscpu/config.hpp"
#include "nscpu/fft.hpp"
#include "test.hpp"

#include <random>

using namespace nscpu;

namespace {

std::vector<cplx> random_signal(std::size_t n, unsigned seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<double> dist;
    std::vector<cplx> a(n);
    for (cplx &x : a) {
        x = cplx(dist(rng), dist(rng));
    }
    return a;
}

double max_diff(const std::vector<cplx> &a, const std::vector<cplx> &b) {
    double m = 0.0;
    for (std::size_t k = 0; k < a.size(); ++k) {
        m = std::max(m, std::abs(a[k] - b[k]));
    }
    return m;
}

} // namespace

TEST_CASE("FFT matches the O(n^2) DFT") {
    for (std::size_t n : {1u, 2u, 8u, 64u, 256u}) {
        std::vector<cplx> a = random_signal(n, 7);
        const std::vector<cplx> ref = dft(a);
        fft(a);
        CHECK_LT(max_diff(a, ref), 1e-10);
    }
}

TEST_CASE("inverse FFT undoes the forward FFT") {
    std::vector<cplx> a = random_signal(1024, 3);
    const std::vector<cplx> orig = a;
    fft(a);
    fft(a, true);
    CHECK_LT(max_diff(a, orig), 1e-12);
}

TEST_CASE("Parseval: energy is the same in both spaces") {
    std::vector<cplx> a = random_signal(512, 11);
    double e_phys = 0.0, e_spec = 0.0;
    for (const cplx &x : a) {
        e_phys += std::norm(x);
    }
    fft(a);
    for (const cplx &x : a) {
        e_spec += std::norm(x);
    }
    CHECK_NEAR(e_spec / 512.0, e_phys, 1e-9 * e_phys);
}

TEST_CASE("a single cosine lands in exactly two bins") {
    const int n = 32, k = 5;
    std::vector<cplx> a(n);
    for (int j = 0; j < n; ++j) {
        a[j] = std::cos(2 * pi * k * j / n);
    }
    fft(a);
    for (int m = 0; m < n; ++m) {
        const double expected = (m == k || m == n - k) ? n / 2.0 : 0.0;
        CHECK_NEAR(std::abs(a[m]), expected, 1e-10);
    }
}

TEST_CASE("spectral derivative of sin(3x) is exact") {
    const int n = 64;
    std::vector<cplx> a(n);
    for (int j = 0; j < n; ++j) {
        a[j] = std::sin(3.0 * 2 * pi * j / n);
    }
    fft(a);
    for (int m = 0; m < n; ++m) {
        const int k = (m == n / 2) ? 0 : wavenumber(m, n);
        a[m] *= cplx(0.0, k);
    }
    fft(a, true);
    for (int j = 0; j < n; ++j) {
        CHECK_NEAR(a[j].real(), 3.0 * std::cos(3.0 * 2 * pi * j / n), 1e-11);
    }
}

TEST_CASE("2D FFT round trip and size checks") {
    std::vector<cplx> a = random_signal(32 * 16, 5);
    const std::vector<cplx> orig = a;
    fft2d(a, 32, 16);
    fft2d(a, 32, 16, true);
    CHECK_LT(max_diff(a, orig), 1e-12);
    CHECK(wavenumber(0, 8) == 0);
    CHECK(wavenumber(3, 8) == 3);
    CHECK(wavenumber(4, 8) == -4);
    CHECK(wavenumber(7, 8) == -1);
    CHECK(!is_power_of_two(12));
}
