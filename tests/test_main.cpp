#include "test.hpp"

#include <chrono>

int main() {
    int failed_cases = 0;
    for (const nstest::Case &c : nstest::registry()) {
        const int before = nstest::failures();
        const auto start = std::chrono::steady_clock::now();
        c.fn();
        const double secs = std::chrono::duration<double>(
                                std::chrono::steady_clock::now() - start)
                                .count();
        const bool ok = nstest::failures() == before;
        std::cout << (ok ? "  ok    " : "  FAIL  ") << c.name << "  ("
                  << secs << " s)\n";
        if (!ok) {
            ++failed_cases;
        }
    }
    std::cout << nstest::registry().size() - failed_cases << "/"
              << nstest::registry().size() << " cases passed\n";
    return failed_cases == 0 ? 0 : 1;
}
