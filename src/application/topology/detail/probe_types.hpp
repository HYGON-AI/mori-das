// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT
#pragma once
#include "mori/application/memory/symmetric_memory.hpp"
#include "mori/application/transport/rdma/rdma.hpp"

namespace mori::application::topology_detail {
struct ProbeState {
  RdmaEndpoint endpoint;
  SymmMemObj source;
  SymmMemObj destination;
  uintptr_t remoteAddress;
  uint32_t remoteKey;
};
// Host-mapped diagnostic memory. Not used for completion or synchronization.
struct ProbeProgress {
  volatile uint32_t stage;  // 1=put, 2=quiet, 3=complete
  volatile uint32_t chunk;
};
}  // namespace mori::application::topology_detail
