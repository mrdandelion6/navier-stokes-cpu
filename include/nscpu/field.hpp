#pragma once

#include <cassert>
#include <cstddef>
#include <vector>

namespace nscpu {

// A 2D array of doubles stored row by row: (i, j) lives at i + nx * j, so i
// (the x index) is the fast, contiguous one. Looping with j outside and i
// inside walks memory in order, which is what the CPU cache wants.
class Field2D {
  public:
    Field2D() = default;
    Field2D(int nx, int ny, double value = 0.0)
        : nx_(nx), ny_(ny), data_(static_cast<std::size_t>(nx) * ny, value) {}

    int nx() const { return nx_; }
    int ny() const { return ny_; }
    std::size_t size() const { return data_.size(); }

    std::size_t index(int i, int j) const {
        assert(i >= 0 && i < nx_ && j >= 0 && j < ny_);
        return static_cast<std::size_t>(i) +
               static_cast<std::size_t>(nx_) * static_cast<std::size_t>(j);
    }

    double &operator()(int i, int j) { return data_[index(i, j)]; }
    double operator()(int i, int j) const { return data_[index(i, j)]; }

    double *data() { return data_.data(); }
    const double *data() const { return data_.data(); }
    std::vector<double> &values() { return data_; }
    const std::vector<double> &values() const { return data_; }

    void fill(double value) { data_.assign(data_.size(), value); }

  private:
    int nx_ = 0;
    int ny_ = 0;
    std::vector<double> data_;
};

// The 3D version: (i, j, k) lives at i + nx * (j + ny * k).
class Field3D {
  public:
    Field3D() = default;
    Field3D(int nx, int ny, int nz, double value = 0.0)
        : nx_(nx), ny_(ny), nz_(nz),
          data_(static_cast<std::size_t>(nx) * ny * nz, value) {}

    int nx() const { return nx_; }
    int ny() const { return ny_; }
    int nz() const { return nz_; }
    std::size_t size() const { return data_.size(); }

    std::size_t index(int i, int j, int k) const {
        assert(i >= 0 && i < nx_ && j >= 0 && j < ny_ && k >= 0 && k < nz_);
        return static_cast<std::size_t>(i) +
               static_cast<std::size_t>(nx_) *
                   (static_cast<std::size_t>(j) +
                    static_cast<std::size_t>(ny_) * static_cast<std::size_t>(k));
    }

    double &operator()(int i, int j, int k) { return data_[index(i, j, k)]; }
    double operator()(int i, int j, int k) const {
        return data_[index(i, j, k)];
    }

    double *data() { return data_.data(); }
    const double *data() const { return data_.data(); }
    std::vector<double> &values() { return data_; }
    const std::vector<double> &values() const { return data_; }

    void fill(double value) { data_.assign(data_.size(), value); }

  private:
    int nx_ = 0;
    int ny_ = 0;
    int nz_ = 0;
    std::vector<double> data_;
};

// Small reductions used everywhere (all OpenMP-parallel when enabled).
double max_abs(const std::vector<double> &v);
double rms(const std::vector<double> &v);
double sum(const std::vector<double> &v);
double dot(const std::vector<double> &a, const std::vector<double> &b);

inline double max_abs(const Field2D &f) { return max_abs(f.values()); }
inline double rms(const Field2D &f) { return rms(f.values()); }
inline double max_abs(const Field3D &f) { return max_abs(f.values()); }
inline double rms(const Field3D &f) { return rms(f.values()); }

} // namespace nscpu
