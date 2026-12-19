#pragma once

#include "nscpu/field.hpp"

#include <string>
#include <utility>
#include <vector>

namespace nscpu {

// Plain-text and image output, with no dependencies. Everything here is
// readable from Python, ParaView, or any image viewer.

// CSV with a header row and one column per series (all the same length).
void write_csv(const std::string &path,
               const std::vector<std::string> &header,
               const std::vector<std::vector<double>> &columns);

// (x, y) pairs as a two-column CSV.
void write_profile_csv(const std::string &path, const std::string &xname,
                       const std::string &yname,
                       const std::vector<std::pair<double, double>> &profile);

// A scalar field as a colour PPM image (row j = 0 at the bottom), scaled
// with a blue-white-red diverging map over [lo, hi]. If lo == hi the range
// is taken symmetric around zero from the data. `scale` repeats each cell
// as a scale-by-scale block of pixels.
void write_ppm(const std::string &path, const Field2D &f, double lo = 0.0,
               double hi = 0.0, int scale = 4);

// Legacy VTK "structured points" files, which ParaView and VisIt open
// directly. A 2D field is written as a single-layer 3D grid.
void write_vtk(const std::string &path, const std::string &name,
               const Field2D &f, double spacing);
void write_vtk_vector(const std::string &path, const std::string &name,
                      const Field3D &u, const Field3D &v, const Field3D &w,
                      double spacing);

} // namespace nscpu
