#include "nscpu/io.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <stdexcept>

namespace nscpu {

namespace {

std::ofstream open(const std::string &path, bool binary = false) {
    std::ofstream out(path, binary ? std::ios::binary : std::ios::out);
    if (!out) {
        throw std::runtime_error("cannot open " + path + " for writing");
    }
    return out;
}

// Blue (-1) -> white (0) -> red (+1).
void diverging(double s, unsigned char rgb[3]) {
    s = std::clamp(s, -1.0, 1.0);
    double r, g, b;
    if (s < 0.0) {
        r = 1.0 + s;
        g = 1.0 + s;
        b = 1.0;
    } else {
        r = 1.0;
        g = 1.0 - s;
        b = 1.0 - s;
    }
    rgb[0] = static_cast<unsigned char>(std::lround(255.0 * r));
    rgb[1] = static_cast<unsigned char>(std::lround(255.0 * g));
    rgb[2] = static_cast<unsigned char>(std::lround(255.0 * b));
}

} // namespace

void write_csv(const std::string &path,
               const std::vector<std::string> &header,
               const std::vector<std::vector<double>> &columns) {
    if (header.size() != columns.size()) {
        throw std::invalid_argument("write_csv: header/column count mismatch");
    }
    std::ofstream out = open(path);
    out << std::setprecision(12);
    for (std::size_t c = 0; c < header.size(); ++c) {
        out << (c ? "," : "") << header[c];
    }
    out << '\n';
    const std::size_t rows = columns.empty() ? 0 : columns.front().size();
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t c = 0; c < columns.size(); ++c) {
            out << (c ? "," : "") << columns[c].at(r);
        }
        out << '\n';
    }
}

void write_profile_csv(const std::string &path, const std::string &xname,
                       const std::string &yname,
                       const std::vector<std::pair<double, double>> &profile) {
    std::vector<double> xs, ys;
    for (const auto &[x, y] : profile) {
        xs.push_back(x);
        ys.push_back(y);
    }
    write_csv(path, {xname, yname}, {xs, ys});
}

void write_ppm(const std::string &path, const Field2D &f, double lo,
               double hi, int scale) {
    if (lo == hi) {
        const double m = max_abs(f);
        lo = -m;
        hi = m > 0.0 ? m : 1.0;
    }
    const double mid = 0.5 * (lo + hi), half = 0.5 * (hi - lo);
    const int w = f.nx() * scale, h = f.ny() * scale;
    std::ofstream out = open(path, true);
    out << "P6\n" << w << ' ' << h << "\n255\n";
    unsigned char rgb[3];
    for (int py = 0; py < h; ++py) {
        const int j = f.ny() - 1 - py / scale; // image rows go top-down
        for (int px = 0; px < w; ++px) {
            diverging((f(px / scale, j) - mid) / half, rgb);
            out.write(reinterpret_cast<const char *>(rgb), 3);
        }
    }
}

void write_vtk(const std::string &path, const std::string &name,
               const Field2D &f, double spacing) {
    std::ofstream out = open(path);
    out << std::setprecision(10);
    out << "# vtk DataFile Version 3.0\n" << name << "\nASCII\n"
        << "DATASET STRUCTURED_POINTS\n"
        << "DIMENSIONS " << f.nx() << ' ' << f.ny() << " 1\n"
        << "ORIGIN 0 0 0\nSPACING " << spacing << ' ' << spacing << ' '
        << spacing << '\n'
        << "POINT_DATA " << f.size() << '\n'
        << "SCALARS " << name << " double 1\nLOOKUP_TABLE default\n";
    for (double x : f.values()) {
        out << x << '\n';
    }
}

void write_vtk_vector(const std::string &path, const std::string &name,
                      const Field3D &u, const Field3D &v, const Field3D &w,
                      double spacing) {
    std::ofstream out = open(path);
    out << std::setprecision(8);
    out << "# vtk DataFile Version 3.0\n" << name << "\nASCII\n"
        << "DATASET STRUCTURED_POINTS\n"
        << "DIMENSIONS " << u.nx() << ' ' << u.ny() << ' ' << u.nz() << '\n'
        << "ORIGIN 0 0 0\nSPACING " << spacing << ' ' << spacing << ' '
        << spacing << '\n'
        << "POINT_DATA " << u.size() << '\n'
        << "VECTORS " << name << " double\n";
    for (std::size_t k = 0; k < u.size(); ++k) {
        out << u.values()[k] << ' ' << v.values()[k] << ' ' << w.values()[k]
            << '\n';
    }
}

} // namespace nscpu
