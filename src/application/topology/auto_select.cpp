// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT
#include "mori/application/topology/auto_select.hpp"
#include "detail/config_file.hpp"
#include "detail/nic_probe.hpp"

#include <hip/hip_runtime_api.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "mori/utils/mori_log.hpp"

namespace mori::application {
namespace {
namespace fs = std::filesystem;
using topology_detail::MappingEntry;
struct Candidate { std::string name; int port; };
struct RankInfo {
  std::string node, bdf, arch;
  std::vector<Candidate> candidates;
};
std::vector<std::string> Gather(BootstrapNetwork& boot, const std::string& value) {
  uint64_t length = value.size() + 1;
  std::vector<uint64_t> lengths(boot.GetWorldSize());
  boot.Allgather(&length, lengths.data(), sizeof(length));
  const auto width = *std::max_element(lengths.begin(), lengths.end());
  if (width > 1024 * 1024) throw std::runtime_error("topology metadata exceeds 1 MiB per rank");
  std::vector<char> send(width, 0), receive(width * lengths.size(), 0);
  std::copy(value.begin(), value.end(), send.begin());
  boot.Allgather(send.data(), receive.data(), width);
  std::vector<std::string> result;
  for (size_t i = 0; i < lengths.size(); ++i)
    result.emplace_back(receive.data() + i * width, lengths[i] - 1);
  return result;
}
void CollectiveError(BootstrapNetwork& boot, const std::string& local) {
  const auto errors = Gather(boot, local);
  for (size_t i = 0; i < errors.size(); ++i)
    if (!errors[i].empty())
      throw std::runtime_error("MORI topology rank " + std::to_string(i) + ": " + errors[i]);
}
std::string Serialize(const RankInfo& info) {
  std::ostringstream out;
  out << std::quoted(info.node) << ' ' << std::quoted(info.bdf) << ' '
      << std::quoted(info.arch) << ' ' << info.candidates.size();
  for (const auto& c : info.candidates)
    out << ' ' << std::quoted(c.name) << ' ' << c.port;
  return out.str();
}
RankInfo Parse(const std::string& value) {
  std::istringstream in(value);
  RankInfo info;
  size_t count = 0;
  in >> std::quoted(info.node) >> std::quoted(info.bdf) >> std::quoted(info.arch) >> count;
  if (!in || count > 4096) throw std::runtime_error("invalid topology metadata");
  info.candidates.resize(count);
  for (auto& c : info.candidates) in >> std::quoted(c.name) >> c.port;
  if (!in) throw std::runtime_error("truncated topology metadata");
  return info;
}
int Lookup(const std::vector<MappingEntry>& entries, const RankInfo& info) {
  for (const auto& entry : entries) {
    if (entry.bdf != info.bdf) continue;
    for (size_t i = 0; i < info.candidates.size(); ++i) {
      const auto& c = info.candidates[i];
      if (entry.nic == c.name && (entry.port == 0 || entry.port == c.port)) return i;
    }
    return -1;
  }
  return -1;
}
}  // namespace

int SelectMeasuredNic(BootstrapNetwork& boot, const ActiveDevicePortList& ports,
                      const std::string& nodeId, bool topologyDisabled) {
  const int rank = boot.GetLocalRank();
  // Even disabled ranks enter this exchange; differing settings cannot leave
  // some ranks probing while others create business endpoints.
  std::ostringstream flags;
  flags << topologyDisabled;
  auto settings = Gather(boot, flags.str());
  for (const auto& value : settings)
    if (value != settings[0]) throw std::runtime_error("topology policy differs between ranks");
  if (topologyDisabled) return -1;

  RankInfo local;
  std::string error;
  std::vector<int> order(ports.size());
  for (size_t i = 0; i < order.size(); ++i) order[i] = i;
  std::sort(order.begin(), order.end(), [&](int a, int b) {
    return std::make_pair(ports[a].first->Name(), ports[a].second) <
           std::make_pair(ports[b].first->Name(), ports[b].second);
  });
  try {
    local.node = nodeId;
    int device = -1;
    char bdf[64]{};
    hipDeviceProp_t properties{};
    if (hipGetDevice(&device) != hipSuccess ||
        hipDeviceGetPCIBusId(bdf, sizeof(bdf), device) != hipSuccess ||
        hipGetDeviceProperties(&properties, device) != hipSuccess)
      throw std::runtime_error("cannot identify current HCU device");
    local.bdf = bdf;
    std::transform(local.bdf.begin(), local.bdf.end(), local.bdf.begin(), ::tolower);
    local.arch = properties.gcnArchName;
    for (int i : order)
      local.candidates.push_back({ports[i].first->Name(), static_cast<int>(ports[i].second)});
  } catch (const std::exception& e) { error = e.what(); }
  CollectiveError(boot, error);
  const auto metadata = Gather(boot, Serialize(local));
  std::vector<RankInfo> peers;
  for (const auto& text : metadata) peers.push_back(Parse(text));
  const fs::path configPath = "/root/topo.config";
  int selected = -1;
  bool existing = false;
  try {
    std::vector<MappingEntry> entries;
    existing = topology_detail::LoadConfig(configPath, entries);
    if (existing) {
      selected = Lookup(entries, local);
      if (selected < 0)
        throw std::runtime_error("/root/topo.config has no active mapping for HCU " + local.bdf +
                                 "; existing file preserved");
    }
  } catch (const std::exception& e) { error = e.what(); }
  CollectiveError(boot, error);
  std::vector<int> selections(boot.GetWorldSize());
  boot.Allgather(&selected, selections.data(), sizeof(selected));
  if (std::all_of(selections.begin(), selections.end(), [](int i) { return i >= 0; })) {
    MORI_APP_INFO("Topology {}: HCU {} -> {} port {}", "/root/topo.config", local.bdf,
                  local.candidates[selected].name, local.candidates[selected].port);
    return order[selected];
  }

  // Group physical HCU devices, not logical HIP ordinals (each process may see only
  // its assigned HCU). Duplicate ranks on an HCU share its representative.
  std::map<std::string, std::map<std::string, int>> nodes;
  for (int r = 0; r < boot.GetWorldSize(); ++r) nodes[peers[r].node].emplace(peers[r].bdf, r);
  auto fallback = [&](const char* reason) {
    if (rank == 0) MORI_APP_INFO("Topology calibration skipped: {}; retaining PCI policy", reason);
    return selected >= 0 ? order[selected] : -1;
  };
  if (nodes.size() < 2) return fallback("no remote node in communicator");
  const size_t gpuCount = nodes.begin()->second.size();
  const size_t nicCount = peers.front().candidates.size();
  if (!nicCount) throw std::runtime_error("automatic topology: no active supported RDMA port");
  std::vector<std::vector<int>> groups;
  for (const auto& [node, gpus] : nodes) {
    if (gpus.size() != gpuCount) throw std::runtime_error("automatic topology needs equal participating HCU device counts per node");
    std::vector<int> representatives;
    for (const auto& [bdf, representative] : gpus) representatives.push_back(representative);
    groups.push_back(std::move(representatives));
  }
  for (const auto& info : peers) {
    if (info.candidates.size() != nicCount)
      throw std::runtime_error("automatic topology needs equal visible active RDMA port counts");
  }
  for (const auto& info : peers) {
    const auto& representative = peers[nodes.at(info.node).begin()->second];
    for (size_t nic = 0; nic < nicCount; ++nic) {
      if (info.candidates[nic].name != representative.candidates[nic].name ||
          info.candidates[nic].port != representative.candidates[nic].port)
        throw std::runtime_error("ranks on a node see different RDMA device lists");
    }
  }
  // Pair sorted active device/port lists. Each index is measured, so hardware
  // names need not be shca_0..3, nor identical on different nodes.
  std::vector<std::vector<std::array<double, 2>>> measurements(
      gpuCount, std::vector<std::array<double, 2>>(nicCount));
  std::vector<std::vector<bool>> valid(gpuCount, std::vector<bool>(nicCount, true));
  if (rank == 0)
    MORI_APP_INFO("Topology calibration: {} nodes, {} HCU devices/node, {} active ports; v1 HCU Put/Quiet",
                  groups.size(), gpuCount, nicCount);
  for (size_t a = 0; a < groups.size(); ++a) {
    for (size_t b = a + 1; b < groups.size(); ++b) {
      for (size_t gpu = 0; gpu < gpuCount; ++gpu) {
        const int first = groups[a][gpu], second = groups[b][gpu];
        for (size_t nic = 0; nic < nicCount; ++nic) {
          if (rank == 0)
            MORI_APP_INFO("Topology probe ranks {}<->{} HCU slot {} NIC slot {}", first, second, gpu, nic);
          auto measured = topology_detail::ProbePair(boot, first, second,
              rank == first || rank == second ? &ports[order[nic]] : nullptr);
          if (rank == 0)
            MORI_APP_INFO("Topology probe bidirectional GB/s: small={} large={}",
                          measured[0], measured[1]);
          for (int size = 0; size < 2; ++size) {
            measurements[gpu][nic][size] += measured[size];
            if (!(measured[size] > 0)) valid[gpu][nic] = false;
          }
        }
      }
    }
  }
  std::vector<std::vector<double>> scores(gpuCount, std::vector<double>(nicCount));
  for (size_t gpu = 0; gpu < gpuCount; ++gpu) {
    for (int size = 0; size < 2; ++size) {
      double maximum = 0;
      for (size_t nic = 0; nic < nicCount; ++nic)
        if (valid[gpu][nic]) maximum = std::max(maximum, measurements[gpu][nic][size]);
      for (size_t nic = 0; nic < nicCount; ++nic)
        if (valid[gpu][nic] && maximum > 0) scores[gpu][nic] += 0.5 * measurements[gpu][nic][size] / maximum;
    }
  }
  // Preserve already available mappings. The shared assignment keeps paired
  // NIC rails aligned across nodes. Conflicting old files fail instead of being
  // silently overwritten or creating untested cross-rail connections.
  for (size_t gpu = 0; gpu < gpuCount; ++gpu) {
    int fixed = -1;
    for (const auto& group : groups) {
      const auto& rep = peers[group[gpu]];
      for (int r = 0; r < boot.GetWorldSize(); ++r) {
        if (peers[r].node != rep.node || peers[r].bdf != rep.bdf || selections[r] < 0) continue;
        if (fixed >= 0 && fixed != selections[r])
          throw std::runtime_error("existing /root/topo.config files conflict across paired HCU/NIC slots");
        fixed = selections[r];
      }
    }
    if (fixed >= 0) for (size_t nic = 0; nic < nicCount; ++nic)
      if (static_cast<int>(nic) != fixed) scores[gpu][nic] = 0;
  }
  const auto assignment = topology_detail::BalancedAssignment(scores);
  const auto& myGpus = nodes.at(local.node);
  std::vector<MappingEntry> entries;
  int index = 0;
  for (const auto& [bdf, representative] : myGpus) {
    const int choice = assignment[index];
    const auto& candidate = peers[representative].candidates[choice];
    entries.push_back({bdf, candidate.name, index++, candidate.port});
    if (bdf == local.bdf) selected = choice;
  }
  // Publish wherever a participating rank's filesystem is missing the file.
  // Concurrent local writers are safe: existing files are never replaced.
  try {
    if (!existing) topology_detail::PublishConfig(configPath, entries);
    std::vector<MappingEntry> published;
    if (!topology_detail::LoadConfig(configPath, published))
      throw std::runtime_error("/root/topo.config missing after publication");
    for (const auto& entry : entries) {
      RankInfo expected = local;
      expected.bdf = entry.bdf;
      const int actual = Lookup(published, expected);
      if (actual < 0 || expected.candidates[actual].name != entry.nic ||
          expected.candidates[actual].port != entry.port)
        throw std::runtime_error("/root/topo.config changed concurrently; preserved existing file, "
                                 "restart initialization to use it");
    }
  } catch (const std::exception& e) { error = e.what(); }
  CollectiveError(boot, error);
  boot.Barrier();
  MORI_APP_INFO("Topology measured: HCU {} -> {} port {}", local.bdf,
                local.candidates[selected].name, local.candidates[selected].port);
  return order[selected];
}
}  // namespace mori::application
