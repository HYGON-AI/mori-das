// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT
// CPU-only: no HIP runtime, NIC, bootstrap or performance measurements.
#include "src/application/topology/detail/mapping.hpp"
#include "src/application/topology/detail/config_file.hpp"
#include <functional>
#include <iostream>
#include <random>
#include <sys/wait.h>

using mori::application::topology_detail::BalancedAssignment;
using mori::application::topology_detail::ReadMapping;

static void Require(bool value) {
  if (!value) throw std::runtime_error("NIC mapping test failed");
}

int main() {
  using namespace mori::application::topology_detail;
  char temporary[] = "/tmp/mori-config-test-XXXXXX";
  Require(mkdtemp(temporary) != nullptr);
  const std::filesystem::path directory(temporary), path = directory / "topo.config";
  std::vector<MappingEntry> loaded;
  Require(!LoadConfig(path, loaded));
  PublishConfig(path, {{"0000:09:00.0", "mlx5_0", 0, 1}});
  Require(LoadConfig(path, loaded) && loaded.size() == 1 && loaded[0].nic == "mlx5_0");
  PublishConfig(path, {{"0000:09:00.0", "mlx5_1", 0, 1}});
  Require(LoadConfig(path, loaded) && loaded[0].nic == "mlx5_0");
  const auto concurrent = directory / "concurrent.config";
  std::vector<pid_t> children;
  for (int i = 0; i < 8; ++i) {
    pid_t child = fork();
    Require(child >= 0);
    if (child == 0) {
      try { PublishConfig(concurrent, {{"0000:09:00.0", "mlx5_" + std::to_string(i), i, 1}}); }
      catch (...) { _exit(1); }
      _exit(0);
    }
    children.push_back(child);
  }
  for (pid_t child : children) {
    int status = 0;
    Require(waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 0);
  }
  Require(LoadConfig(concurrent, loaded) && loaded.size() == 1 &&
          loaded[0].nic == "mlx5_" + std::to_string(loaded[0].index));
  for (const auto& file : std::filesystem::directory_iterator(directory))
    Require(file.path() == path || file.path() == concurrent);
  { std::ofstream invalid(path); invalid << "invalid\n"; }
  bool invalidRejected = false;
  try { LoadConfig(path, loaded); } catch (const std::runtime_error&) { invalidRejected = true; }
  Require(invalidRejected);
  std::filesystem::remove_all(directory);

  std::istringstream config("# legacy format\n0000:0A:00.0 shca_1 7\n"
                            "0000:0b:00.0 mlx5_2 0 2 # explicit port\n");
  auto entries = ReadMapping(config);
  Require(entries.size() == 2 && entries[0].bdf == "0000:0a:00.0" &&
          entries[0].nic == "shca_1" && entries[0].index == 7 && entries[0].port == 0 &&
          entries[1].port == 2);
  for (const auto* text : {"gpu nic\n", "gpu nic 0 rubbish\n", "gpu nic 0 -1\n",
                           "gpu nic 0 1 extra\n", "GPU nic 0\ngpu nic 1\n"}) {
    bool rejected = false;
    try { std::istringstream input(text); ReadMapping(input); }
    catch (const std::runtime_error&) { rejected = true; }
    Require(rejected);
  }
  // Compare the polynomial solver against exhaustive enumeration, including
  // G<N, G%N!=0, ties, forbidden candidates and infeasible balanced assignments.
  std::mt19937 random(20261208);
  for (int g = 1; g <= 7; ++g) for (int n = 1; n <= 4; ++n) {
    for (int trial = 0; trial < 30; ++trial) {
      std::vector<std::vector<double>> scores(g, std::vector<double>(n));
      for (auto& row : scores) for (auto& value : row) value = random() % 6;
      double optimum = -1;
      std::vector<int> counts(n);
      std::function<void(int, double)> search = [&](int gpu, double sum) {
        if (gpu == g) {
          for (int count : counts) if (count < g / n || count > (g + n - 1) / n) return;
          optimum = std::max(optimum, sum);
          return;
        }
        for (int nic = 0; nic < n; ++nic) {
          if (scores[gpu][nic] == 0 || counts[nic] >= (g + n - 1) / n) continue;
          ++counts[nic]; search(gpu + 1, sum + scores[gpu][nic]); --counts[nic];
        }
      };
      search(0, 0);
      bool feasible = true;
      std::vector<int> assignment;
      try { assignment = BalancedAssignment(scores); }
      catch (const std::runtime_error&) { feasible = false; }
      Require(feasible == (optimum >= 0));
      if (!feasible) continue;
      double sum = 0;
      for (int gpu = 0; gpu < g; ++gpu) { ++counts[assignment[gpu]]; sum += scores[gpu][assignment[gpu]]; }
      Require(sum == optimum);
      for (int count : counts) Require(count >= g / n && count <= (g + n - 1) / n);
      Require(assignment == BalancedAssignment(scores));
    }
  }
  std::cout << "Config publication, parser and 840 exhaustive assignment comparisons passed\n";
}
