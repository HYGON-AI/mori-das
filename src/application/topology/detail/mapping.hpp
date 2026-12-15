// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <cmath>
#include <cctype>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace mori::application::topology_detail {

struct MappingEntry {
  std::string bdf;
  std::string nic;
  int index = 0;  // Compatibility field, not a NIC ordinal or port number.
  int port = 0;   // Zero means first active port (legacy three-column files).
};

inline std::vector<MappingEntry> ReadMapping(std::istream& input) {
  std::vector<MappingEntry> entries;
  std::string line;
  while (std::getline(input, line)) {
    line = line.substr(0, line.find('#'));
    std::istringstream row(line);
    MappingEntry entry;
    if (!(row >> entry.bdf)) continue;
    if (!(row >> entry.nic >> entry.index)) throw std::runtime_error("invalid topology row");
    row >> std::ws;
    if (!row.eof() && !(row >> entry.port)) throw std::runtime_error("invalid topology port");
    std::string extra;
    if (entry.port < 0 || (row >> extra)) throw std::runtime_error("invalid topology row suffix");
    for (auto& c : entry.bdf) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    for (const auto& previous : entries) {
      if (previous.bdf == entry.bdf) throw std::runtime_error("duplicate HCU device in topology file");
    }
    entries.push_back(std::move(entry));
  }
  return entries;
}

// Maximum-weight balanced assignment. Each NIC receives floor(G/N) or ceil(G/N)
// HCU devices, including G<N. Dummy rows can consume only each NIC's optional last slot;
// this enforces the lower bound as well as the upper bound. No exponential search.
inline std::vector<int> BalancedAssignment(const std::vector<std::vector<double>>& scores) {
  if (scores.empty()) return {};
  const int g = scores.size(), n = scores.front().size();
  if (n == 0) throw std::runtime_error("no topology candidates");
  for (const auto& row : scores) {
    if (row.size() != static_cast<size_t>(n)) throw std::runtime_error("ragged score matrix");
  }
  const int slots = (g + n - 1) / n, size = slots * n;
  constexpr double forbidden = 1e12;
  auto cost = [&](int row, int col) {
    if (row >= g) return col % slots == slots - 1 ? 0.0 : forbidden;
    const double score = scores[row][col / slots];
    return std::isfinite(score) && score > 0 ? -score : forbidden;
  };
  std::vector<double> u(size + 1), v(size + 1);
  std::vector<int> p(size + 1), way(size + 1);
  for (int i = 1; i <= size; ++i) {
    p[0] = i;
    int j0 = 0;
    std::vector<double> minv(size + 1, forbidden * 2);
    std::vector<bool> used(size + 1, false);
    do {
      used[j0] = true;
      const int i0 = p[j0];
      double delta = forbidden * 2;
      int j1 = 0;
      for (int j = 1; j <= size; ++j) {
        if (used[j]) continue;
        const double cur = cost(i0 - 1, j - 1) - u[i0] - v[j];
        if (cur < minv[j]) { minv[j] = cur; way[j] = j0; }
        if (minv[j] < delta) { delta = minv[j]; j1 = j; }
      }
      for (int j = 0; j <= size; ++j) {
        if (used[j]) { u[p[j]] += delta; v[j] -= delta; }
        else minv[j] -= delta;
      }
      j0 = j1;
    } while (p[j0] != 0);
    do {
      const int j1 = way[j0];
      p[j0] = p[j1];
      j0 = j1;
    } while (j0);
  }
  std::vector<int> result(g, -1);
  for (int j = 1; j <= size; ++j) {
    if (cost(p[j] - 1, j - 1) >= forbidden)
      throw std::runtime_error("no valid balanced topology assignment");
    if (p[j] <= g) result[p[j] - 1] = (j - 1) / slots;
  }
  return result;
}

}  // namespace mori::application::topology_detail
