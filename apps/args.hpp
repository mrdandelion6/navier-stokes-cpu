#pragma once

// Minimal "key=value" command-line parsing for the example programs:
//     ./cavity n=64 re=400 solver=multigrid out=results
#include <cstdlib>
#include <iostream>
#include <map>
#include <string>

class Args {
  public:
    Args(int argc, char **argv) {
        for (int k = 1; k < argc; ++k) {
            const std::string a = argv[k];
            const auto eq = a.find('=');
            if (eq == std::string::npos) {
                std::cerr << "ignoring argument '" << a
                          << "' (expected key=value)\n";
                continue;
            }
            values_[a.substr(0, eq)] = a.substr(eq + 1);
        }
    }

    std::string get(const std::string &key, const std::string &fallback) const {
        const auto it = values_.find(key);
        return it == values_.end() ? fallback : it->second;
    }
    double get(const std::string &key, double fallback) const {
        const auto it = values_.find(key);
        return it == values_.end() ? fallback : std::atof(it->second.c_str());
    }
    int get(const std::string &key, int fallback) const {
        const auto it = values_.find(key);
        return it == values_.end() ? fallback : std::atoi(it->second.c_str());
    }

  private:
    std::map<std::string, std::string> values_;
};
