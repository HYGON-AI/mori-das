// Copyright © 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

#include "mori/build_config.hpp"

#if MORI_USE_DTK

#include <stddef.h>

#include <limits>
#include <numeric>

#include <hip/hip_hsa_ext.h>
#include <hip/hip_runtime_api.h>

namespace mori {
namespace cco {
namespace hcu {

using NativeFabricHandle = hipFabricHandle_t;

static_assert(sizeof(NativeFabricHandle) == 256,
              "DTK hipFabricHandle_t ABI must be 256 bytes");
static_assert(static_cast<int>(hipMemHandleTypeFabric) == 0x8,
              "DTK Fabric handle type ABI must be 0x8");

constexpr size_t kFabricExportAlignment = 2ULL << 20;
constexpr size_t kFabricMapAlignment = 4ULL << 20;

inline bool EffectiveFabricGranularity(size_t runtimeGranularity, size_t* effective) {
  if (runtimeGranularity == 0 || effective == nullptr) return false;

  size_t value = runtimeGranularity;
  for (size_t alignment : {kFabricExportAlignment, kFabricMapAlignment}) {
    const size_t divisor = std::gcd(value, alignment);
    const size_t factor = alignment / divisor;
    if (value > std::numeric_limits<size_t>::max() / factor) return false;
    value *= factor;
  }
  *effective = value;
  return true;
}

}  // namespace hcu
}  // namespace cco
}  // namespace mori

#endif  // MORI_USE_DTK
