#include "nscpu/fft.hpp"

#include "nscpu/config.hpp"

#include <cmath>
#include <stdexcept>
#include <utility>

namespace nscpu {

bool is_power_of_two(std::size_t n) { return n > 0 && (n & (n - 1)) == 0; }

void fft(std::vector<cplx> &a, bool inverse) {
    const std::size_t n = a.size();
    if (!is_power_of_two(n)) {
        throw std::invalid_argument("fft: size must be a power of two");
    }
    // 1. Reorder by bit-reversed index, so the butterflies below can work in
    //    place on neighbouring blocks.
    for (std::size_t i = 1, j = 0; i < n; ++i) {
        std::size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) {
            j ^= bit;
        }
        j ^= bit;
        if (i < j) {
            std::swap(a[i], a[j]);
        }
    }
    // 2. Combine pairs of length-len/2 transforms into length-len ones.
    const double sign = inverse ? 1.0 : -1.0;
    for (std::size_t len = 2; len <= n; len <<= 1) {
        const double angle = sign * 2.0 * pi / static_cast<double>(len);
        const cplx wlen(std::cos(angle), std::sin(angle));
        for (std::size_t start = 0; start < n; start += len) {
            cplx w(1.0, 0.0);
            for (std::size_t k = 0; k < len / 2; ++k) {
                const cplx even = a[start + k];
                const cplx odd = a[start + k + len / 2] * w;
                a[start + k] = even + odd;
                a[start + k + len / 2] = even - odd;
                w *= wlen;
            }
        }
    }
    if (inverse) {
        const double scale = 1.0 / static_cast<double>(n);
        for (cplx &x : a) {
            x *= scale;
        }
    }
}

std::vector<cplx> dft(const std::vector<cplx> &a, bool inverse) {
    const std::size_t n = a.size();
    const double sign = inverse ? 1.0 : -1.0;
    std::vector<cplx> out(n);
    for (std::size_t k = 0; k < n; ++k) {
        cplx s(0.0, 0.0);
        for (std::size_t j = 0; j < n; ++j) {
            const double angle = sign * 2.0 * pi * static_cast<double>(j * k) /
                                 static_cast<double>(n);
            s += a[j] * cplx(std::cos(angle), std::sin(angle));
        }
        out[k] = inverse ? s / static_cast<double>(n) : s;
    }
    return out;
}

void fft2d(std::vector<cplx> &a, int nx, int ny, bool inverse) {
    if (a.size() != static_cast<std::size_t>(nx) * ny) {
        throw std::invalid_argument("fft2d: size mismatch");
    }
    // Rows are independent of each other, and so are columns: each thread
    // takes its own rows (then columns) with its own scratch buffer.
    NSCPU_OMP(omp parallel for)
    for (int j = 0; j < ny; ++j) {
        std::vector<cplx> row(a.begin() + static_cast<long>(j) * nx,
                              a.begin() + static_cast<long>(j + 1) * nx);
        fft(row, inverse);
        std::copy(row.begin(), row.end(), a.begin() + static_cast<long>(j) * nx);
    }
    NSCPU_OMP(omp parallel for)
    for (int i = 0; i < nx; ++i) {
        std::vector<cplx> col(ny);
        for (int j = 0; j < ny; ++j) {
            col[j] = a[i + static_cast<std::size_t>(nx) * j];
        }
        fft(col, inverse);
        for (int j = 0; j < ny; ++j) {
            a[i + static_cast<std::size_t>(nx) * j] = col[j];
        }
    }
}

int wavenumber(int i, int n) { return i < n / 2 ? i : i - n; }

} // namespace nscpu
