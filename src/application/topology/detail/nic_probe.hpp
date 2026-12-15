// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT
#pragma once
#include <array>
#include "mori/application/bootstrap/base_bootstrap.hpp"
#include "mori/application/transport/rdma/rdma.hpp"

namespace mori::application::topology_detail {
constexpr size_t kProbeSizes[] = {128UL * 7168, 4096UL * 7168 * 2};
// Every bootstrap rank participates in this call, but only first/second use a
// HCU or allocate endpoints. A zero score means that candidate failed.
std::array<double, 2> ProbePair(BootstrapNetwork& boot, int first, int second,
                               const ActiveDevicePort* localPort);
}  // namespace mori::application::topology_detail
