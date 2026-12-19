#pragma once

#include <chrono>

namespace nscpu {

// Wall-clock stopwatch for the benchmarks.
class Timer {
  public:
    Timer() : start_(clock::now()) {}
    void reset() { start_ = clock::now(); }
    double seconds() const {
        return std::chrono::duration<double>(clock::now() - start_).count();
    }

  private:
    using clock = std::chrono::steady_clock;
    clock::time_point start_;
};

} // namespace nscpu
