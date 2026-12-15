// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT
#pragma once
#include <string>
#include "mori/application/bootstrap/base_bootstrap.hpp"
#include "mori/application/transport/rdma/rdma.hpp"

namespace mori::application {
// Collective over boot. Returns an index into ports, or -1 to retain the normal
// PCI topology policy (e.g. a single-node communicator). Never initializes SHMEM.
int SelectMeasuredNic(BootstrapNetwork& boot, const ActiveDevicePortList& ports,
                      const std::string& nodeId, bool topologyDisabled);
}
