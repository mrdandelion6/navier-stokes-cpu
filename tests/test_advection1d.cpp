#include "nscpu/advection1d.hpp"
#include "nscpu/config.hpp"
#include "nscpu/field.hpp"
#include "test.hpp"

using namespace nscpu;

namespace {

// Cell averages of sin(2 pi x) on n cells of [0, 1].
std::vector<double> sine_cells(int n) {
    std::vector<double> u(n);
    const double dx = 1.0 / n;
    for (int i = 0; i < n; ++i) {
        const double a = i * dx, b = (i + 1) * dx;
        u[i] = (std::cos(2 * pi * a) - std::cos(2 * pi * b)) / (2 * pi * dx);
    }
    return u;
}

std::vector<double> square_cells(int n) {
    std::vector<double> u(n);
    for (int i = 0; i < n; ++i) {
        const double x = (i + 0.5) / n;
        u[i] = (x > 0.25 && x < 0.5) ? 1.0 : 0.0;
    }
    return u;
}

// Advect for one full period (the exact answer is the initial data) and
// return the max error (l1 = false) or the mean absolute error (l1 = true).
double period_error(int n, AdvectionScheme scheme,
                    Limiter limiter = Limiter::VanLeer, bool l1 = false) {
    std::vector<double> u = sine_cells(n);
    const std::vector<double> exact = u;
    const double dx = 1.0 / n, dt = 0.5 * dx; // Courant number 0.5
    advection1d_run(u, 1.0, dx, dt, 2 * n, scheme, limiter);
    double max_err = 0.0, sum_err = 0.0;
    for (int i = 0; i < n; ++i) {
        max_err = std::max(max_err, std::abs(u[i] - exact[i]));
        sum_err += std::abs(u[i] - exact[i]);
    }
    return l1 ? sum_err / n : max_err;
}

} // namespace

TEST_CASE("upwind is first order") {
    const double order = observed_order(period_error(64, AdvectionScheme::Upwind),
                                        period_error(128, AdvectionScheme::Upwind));
    CHECK_NEAR(order, 1.0, 0.15);
}

TEST_CASE("Lax-Wendroff is second order") {
    const double order =
        observed_order(period_error(64, AdvectionScheme::LaxWendroff),
                       period_error(128, AdvectionScheme::LaxWendroff));
    CHECK_NEAR(order, 2.0, 0.15);
}

TEST_CASE("MUSCL: second order on average, first order at smooth extrema") {
    for (Limiter lim : {Limiter::VanLeer, Limiter::MC}) {
        // Away from the two extrema of the sine the limiter does nothing, so
        // the average (L1) error converges at close to second order...
        const double l1 = observed_order(
            period_error(64, AdvectionScheme::MUSCL, lim, true),
            period_error(128, AdvectionScheme::MUSCL, lim, true));
        CHECK_LT(1.6, l1);
        // ...but at the extrema every TVD limiter clips the slope to zero,
        // and the max error there is only first order. That is the price of
        // having no wiggles (a theorem, not a bug).
        const double linf =
            observed_order(period_error(64, AdvectionScheme::MUSCL, lim),
                           period_error(128, AdvectionScheme::MUSCL, lim));
        std::cout << "    MUSCL order: L1 " << l1 << ", max " << linf << '\n';
        CHECK_LT(linf + 0.3, l1);
    }
    // Without a limiter it is a clean second order.
    const double order = observed_order(
        period_error(64, AdvectionScheme::MUSCL, Limiter::Unlimited),
        period_error(128, AdvectionScheme::MUSCL, Limiter::Unlimited));
    CHECK_NEAR(order, 2.0, 0.15);
}

TEST_CASE("TVD limiters create no new extrema on a square wave") {
    for (Limiter lim : {Limiter::Minmod, Limiter::VanLeer, Limiter::MC,
                        Limiter::Superbee}) {
        std::vector<double> u = square_cells(200);
        advection1d_run(u, 1.0, 1.0 / 200, 0.4 / 200, 250,
                        AdvectionScheme::MUSCL, lim);
        double lo = 1e9, hi = -1e9;
        for (double x : u) {
            lo = std::min(lo, x);
            hi = std::max(hi, x);
        }
        CHECK_LT(hi, 1.0 + 1e-12);
        CHECK_LT(-1e-12, lo);
    }
}

TEST_CASE("Lax-Wendroff overshoots at a jump (Godunov's theorem)") {
    std::vector<double> u = square_cells(200);
    advection1d_run(u, 1.0, 1.0 / 200, 0.4 / 200, 250,
                    AdvectionScheme::LaxWendroff);
    double hi = -1e9;
    for (double x : u) {
        hi = std::max(hi, x);
    }
    CHECK_LT(1.05, hi);
}

TEST_CASE("every scheme conserves the total exactly") {
    for (AdvectionScheme s :
         {AdvectionScheme::Upwind, AdvectionScheme::LaxFriedrichs,
          AdvectionScheme::LaxWendroff, AdvectionScheme::MUSCL}) {
        std::vector<double> u = square_cells(100);
        const double before = sum(u);
        advection1d_run(u, -0.7, 0.01, 0.009, 300, s);
        CHECK_NEAR(sum(u), before, 1e-11);
    }
}

TEST_CASE("negative velocity moves data to the left") {
    std::vector<double> u = square_cells(100); // pulse on (0.25, 0.5)
    advection1d_run(u, -1.0, 0.01, 0.005, 20, AdvectionScheme::MUSCL);
    // After t = 0.1 the pulse sits on (0.15, 0.4).
    CHECK_LT(0.9, u[30]);
    CHECK_LT(u[45], 0.1);
}
