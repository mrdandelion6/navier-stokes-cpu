#pragma once

// A tiny self-contained test framework (no dependencies, so it builds on
// machines without internet access).
//
//     TEST_CASE("name") { CHECK(x == 1); CHECK_NEAR(a, b, 1e-12); }
//
// Each test file is linked with test_main.cpp, which runs every registered
// case and returns non-zero if any check failed.

#include <cmath>
#include <functional>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace nstest {

struct Case {
    std::string name;
    std::function<void()> fn;
};

inline std::vector<Case> &registry() {
    static std::vector<Case> cases;
    return cases;
}

inline int &failures() {
    static int count = 0;
    return count;
}

struct Register {
    Register(const char *name, std::function<void()> fn) {
        registry().push_back({name, std::move(fn)});
    }
};

inline void fail(const char *file, int line, const std::string &msg) {
    ++failures();
    std::cerr << "    FAILED " << file << ":" << line << ": " << msg << '\n';
}

} // namespace nstest

#define NSTEST_CAT2(a, b) a##b
#define NSTEST_CAT(a, b) NSTEST_CAT2(a, b)
#define TEST_CASE(name)                                                        \
    static void NSTEST_CAT(nstest_fn_, __LINE__)();                            \
    static nstest::Register NSTEST_CAT(nstest_reg_, __LINE__)(                 \
        name, NSTEST_CAT(nstest_fn_, __LINE__));                               \
    static void NSTEST_CAT(nstest_fn_, __LINE__)()

#define CHECK(cond)                                                            \
    do {                                                                       \
        if (!(cond)) {                                                         \
            nstest::fail(__FILE__, __LINE__, #cond);                           \
        }                                                                      \
    } while (0)

#define CHECK_NEAR(a, b, tol)                                                  \
    do {                                                                       \
        const double nstest_a = (a), nstest_b = (b), nstest_t = (tol);         \
        if (!(std::abs(nstest_a - nstest_b) <= nstest_t)) {                    \
            std::ostringstream nstest_s;                                       \
            nstest_s << #a << " = " << nstest_a << ", " << #b << " = "         \
                     << nstest_b << ", |diff| = "                              \
                     << std::abs(nstest_a - nstest_b) << " > " << nstest_t;    \
            nstest::fail(__FILE__, __LINE__, nstest_s.str());                  \
        }                                                                      \
    } while (0)

// Checks a < b and prints both values if not.
#define CHECK_LT(a, b)                                                         \
    do {                                                                       \
        const double nstest_a = (a), nstest_b = (b);                           \
        if (!(nstest_a < nstest_b)) {                                          \
            std::ostringstream nstest_s;                                       \
            nstest_s << #a << " = " << nstest_a << " is not < " << #b          \
                     << " = " << nstest_b;                                     \
            nstest::fail(__FILE__, __LINE__, nstest_s.str());                  \
        }                                                                      \
    } while (0)

// Observed order of convergence from errors on grids h and h / 2.
inline double observed_order(double coarse_error, double fine_error) {
    return std::log2(coarse_error / fine_error);
}
