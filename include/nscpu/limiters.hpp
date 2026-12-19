#pragma once

#include <algorithm>
#include <cmath>

namespace nscpu {

// Slope limiters for MUSCL reconstruction. Each takes the backward and
// forward differences around a cell (a = u_i - u_{i-1}, b = u_{i+1} - u_i)
// and returns the slope (times dx) to use inside the cell. Near a jump or an
// extremum (a and b of opposite sign) they all return 0, which drops the
// scheme back to first order there and stops new wiggles from appearing.
enum class Limiter {
    None,     // no reconstruction: first-order (piecewise constant)
    Minmod,   // most diffusive TVD limiter
    VanLeer,  // smooth, a good default
    MC,       // monotonized central
    Superbee, // most compressive: sharpest jumps, can square off smooth peaks
    Unlimited // central slope (a + b) / 2, not TVD (Fromm's scheme)
};

inline double minmod(double a, double b) {
    if (a * b <= 0.0) {
        return 0.0;
    }
    return a > 0.0 ? std::min(a, b) : std::max(a, b);
}

inline double limited_slope(Limiter limiter, double a, double b) {
    switch (limiter) {
    case Limiter::None:
        return 0.0;
    case Limiter::Unlimited:
        return 0.5 * (a + b);
    case Limiter::Minmod:
        return minmod(a, b);
    case Limiter::VanLeer:
        return (a * b <= 0.0) ? 0.0 : 2.0 * a * b / (a + b);
    case Limiter::MC: {
        if (a * b <= 0.0) {
            return 0.0;
        }
        const double s = a > 0.0 ? 1.0 : -1.0;
        return s * std::min({2.0 * std::abs(a), 2.0 * std::abs(b),
                             0.5 * std::abs(a + b)});
    }
    case Limiter::Superbee: {
        if (a * b <= 0.0) {
            return 0.0;
        }
        const double s = a > 0.0 ? 1.0 : -1.0;
        const double fa = std::abs(a), fb = std::abs(b);
        return s * std::max(std::min(2.0 * fa, fb), std::min(fa, 2.0 * fb));
    }
    }
    return 0.0;
}

} // namespace nscpu
