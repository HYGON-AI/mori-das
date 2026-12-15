// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT
#include "detail/nic_probe.hpp"
#include "detail/probe_types.hpp"

#include <hip/hip_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <thread>
#include <vector>

#include "mori/utils/mori_log.hpp"

namespace mori::application::topology_detail {
const void* ProbeImage();
namespace {
void Hip(hipError_t status) {
  if (status != hipSuccess) throw std::runtime_error(hipGetErrorString(status));
}

struct Session {
  std::unique_ptr<RdmaDeviceContext> context;
  RdmaEndpoint endpoint;
  void* source = nullptr;
  void* destination = nullptr;
  ProbeState* state = nullptr;
  ProbeProgress* progress = nullptr;
  ProbeProgress* progressDevice = nullptr;
  hipModule_t module = nullptr;
  hipFunction_t init = nullptr, transfer = nullptr;
  hipStream_t stream = nullptr;
  hipEvent_t start = nullptr, stop = nullptr;
  RdmaMemoryRegion sourceMr, destinationMr;

  ~Session() {
    // No pending HCU work on any returning path. A stuck HCU is fatal below;
    // freeing resources under a running RDMA kernel is never a safe fallback.
    context.reset();  // Destroy QPs before deregistering/freeing payload memory.
    if (module) (void)hipModuleUnload(module);
    if (start) (void)hipEventDestroy(start);
    if (stop) (void)hipEventDestroy(stop);
    if (stream) (void)hipStreamDestroy(stream);
    if (state) (void)hipFree(state);
    if (source) (void)hipFree(source);
    if (destination) (void)hipFree(destination);
    if (progress) (void)hipHostFree(progress);
  }

  void Open(const ActiveDevicePort& port) {
    context.reset(port.first->CreateRdmaDeviceContext());
    if (!context) throw std::runtime_error("cannot create probe RDMA context");
    RdmaEndpointConfig config;
    config.portId = port.second;
    if (const char* gid = std::getenv("MORI_IB_GID_INDEX")) config.gidIdx = std::atoi(gid);
    config.maxMsgsNum = 4096;
    config.maxCqeNum = port.first->GetDeviceAttr()->orig_attr.vendor_id ==
                              static_cast<uint32_t>(RdmaDeviceVendorId::Broadcom) ? 1 : 4096;
    config.alignment = 4096;
    config.onGpu = true;
    endpoint = context->CreateRdmaEndpoint(config);
    Hip(hipMalloc(&source, kProbeSizes[1]));
    Hip(hipMalloc(&destination, kProbeSizes[1]));
    sourceMr = context->RegisterRdmaMemoryRegion(source, kProbeSizes[1]);
    destinationMr = context->RegisterRdmaMemoryRegion(destination, kProbeSizes[1]);
    Hip(hipMalloc(&state, sizeof(ProbeState)));
    Hip(hipHostMalloc(&progress, sizeof(ProbeProgress), hipHostMallocMapped | hipHostMallocCoherent));
    Hip(hipHostGetDevicePointer(reinterpret_cast<void**>(&progressDevice), progress, 0));
    progress->stage = progress->chunk = 0;
    Hip(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    Hip(hipEventCreate(&start));
    Hip(hipEventCreate(&stop));
    Hip(hipModuleLoadData(&module, ProbeImage()));
    Hip(hipModuleGetFunction(&init, module, "MoriTopologyInit"));
    Hip(hipModuleGetFunction(&transfer, module, "MoriTopologyTransfer"));
  }

  void Connect(const RdmaEndpointHandle& remote, const RdmaMemoryRegion& remoteMr) {
    context->ConnectEndpoint(endpoint.handle, remote);
    ProbeState host{};
    host.endpoint = endpoint;  // Preserve all provider-owned device handles.
    host.source.localPtr = source;
    host.source.lkey = sourceMr.lkey;
    host.source.size = kProbeSizes[1];
    host.destination.localPtr = destination;
    host.destination.size = kProbeSizes[1];
    host.remoteAddress = remoteMr.addr;
    host.remoteKey = remoteMr.rkey;
    Hip(hipMemcpy(state, &host, sizeof(host), hipMemcpyHostToDevice));
    void* args[] = {&state};
    Hip(hipModuleLaunchKernel(init, 1, 1, 1, 1, 1, 1, 0, stream, args, nullptr));
    Hip(hipStreamSynchronize(stream));
  }

  double Run(size_t bytes, int rank, int peer, int trial) {
    progress->stage = progress->chunk = 0;
    void* args[] = {&state, &bytes, &progressDevice};
    Hip(hipEventRecord(start, stream));
    Hip(hipModuleLaunchKernel(transfer, 1, 1, 1, 64, 1, 1, 0, stream, args, nullptr));
    const hipError_t recordStatus = hipEventRecord(stop, stream);
    if (recordStatus != hipSuccess) {
      std::fprintf(stderr, "MORI topology: cannot record HIP completion event: %s\n",
                   hipGetErrorString(recordStatus));
      std::fflush(stderr);
      std::_Exit(EXIT_FAILURE);
    }
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    for (;;) {
      const hipError_t result = hipEventQuery(stop);
      if (result == hipSuccess) break;
      if (result != hipErrorNotReady || std::chrono::steady_clock::now() > deadline) {
        std::fprintf(stderr,
            "MORI topology probe HCU failure: rank=%d peer=%d nic=%s port=%u qpn=%u "
            "bytes=%zu trial=%d stage=%s chunk=%u error=%s. Aborting; no topology file written.\n",
            rank, peer, context->GetRdmaDevice()->Name().c_str(), endpoint.handle.portId,
            endpoint.handle.qpn, bytes, trial,
            progress->stage == 1 ? "put" : progress->stage == 2 ? "quiet" :
            progress->stage == 3 ? "completed" : "launch",
            progress->chunk, result == hipErrorNotReady ? "HCU timeout after 30s" : hipGetErrorString(result));
        std::fflush(stderr);
        // A device fault/timeout can leave DMA outstanding. Do not unwind into
        // hipFree or silently continue with a potentially poisoned HCU context.
        std::_Exit(EXIT_FAILURE);
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    float ms = 0;
    Hip(hipEventElapsedTime(&ms, start, stop));
    return ms;
  }
};

bool ExchangeStatus(BootstrapNetwork& boot, const std::string& error) {
  struct Status { char error[512]{}; } local;
  std::snprintf(local.error, sizeof(local.error), "%s", error.c_str());
  std::vector<Status> all(boot.GetWorldSize());
  boot.Allgather(&local, all.data(), sizeof(local));
  bool ok = true;
  for (int rank = 0; rank < boot.GetWorldSize(); ++rank) {
    if (all[rank].error[0]) {
      ok = false;
      if (boot.GetLocalRank() == 0)
        MORI_APP_WARN("Topology probe rank {}: {}", rank, all[rank].error);
    }
  }
  return ok;
}

unsigned char Pattern(size_t offset, int rank, int trial) {
  return static_cast<unsigned char>((offset * 131) ^ (offset >> 8) ^ (rank * 17 + trial + 1));
}
}  // namespace

std::array<double, 2> ProbePair(BootstrapNetwork& boot, int first, int second,
                               const ActiveDevicePort* localPort) {
  const int rank = boot.GetLocalRank();
  const bool active = rank == first || rank == second;
  const int peer = rank == first ? second : first;
  std::unique_ptr<Session> session;
  std::string error;
  struct Exchange { RdmaEndpointHandle handle; RdmaMemoryRegion mr; } mine{};
  try {
    if (active) {
      if (!localPort) throw std::runtime_error("missing active candidate port");
      session = std::make_unique<Session>();
      session->Open(*localPort);
      mine.handle = session->endpoint.handle;
      mine.mr = session->destinationMr;
    }
  } catch (const std::exception& e) { error = e.what(); }
  if (!ExchangeStatus(boot, error)) return {};
  std::vector<Exchange> all(boot.GetWorldSize());
  boot.Allgather(&mine, all.data(), sizeof(mine));
  try {
    if (active) session->Connect(all[peer].handle, all[peer].mr);
  } catch (const std::exception& e) { error = e.what(); }
  if (!ExchangeStatus(boot, error)) return {};

  std::array<double, 2> scores{};
  for (int size = 0; size < 2; ++size) {
    const size_t bytes = kProbeSizes[size];
    std::vector<double> samples;
    for (int trial = 0; trial < 4; ++trial) {  // one warmup, three measured trials
      std::vector<unsigned char> host;
      try {
        if (active) {
          host.resize(bytes);
          for (size_t i = 0; i < bytes; ++i) host[i] = Pattern(i, rank, trial);
          Hip(hipMemcpy(session->source, host.data(), bytes, hipMemcpyHostToDevice));
          Hip(hipMemset(session->destination, 0, bytes));
          Hip(hipDeviceSynchronize());
        }
      } catch (const std::exception& e) { error = e.what(); }
      if (!ExchangeStatus(boot, error)) return {};
      double elapsed = 0;
      // Status exchange above is the before-transfer barrier. Exchange below
      // waits for BOTH HCU devices before either rank reads or clears a destination.
      try { if (active) elapsed = session->Run(bytes, rank, peer, trial); }
      catch (const std::exception& e) { error = e.what(); }
      if (!ExchangeStatus(boot, error)) return {};
      std::vector<double> times(boot.GetWorldSize());
      boot.Allgather(&elapsed, times.data(), sizeof(elapsed));
      try {
        if (active) {
          Hip(hipMemcpy(host.data(), session->destination, bytes, hipMemcpyDeviceToHost));
          for (size_t i = 0; i < bytes; ++i) {
            if (host[i] != Pattern(i, peer, trial))
              throw std::runtime_error("payload mismatch at byte " + std::to_string(i));
          }
        }
      } catch (const std::exception& e) { error = e.what(); }
      if (!ExchangeStatus(boot, error)) return {};
      const double duration = std::max(times[first], times[second]);
      if (!(duration > 0)) return {};
      if (trial) samples.push_back(2.0 * bytes / (duration * 1e6));
    }
    std::sort(samples.begin(), samples.end());
    scores[size] = samples[samples.size() / 2];
  }
  return scores;
}
}  // namespace mori::application::topology_detail
