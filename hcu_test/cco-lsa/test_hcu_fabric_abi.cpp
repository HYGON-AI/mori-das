// Copyright © 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#include <cstdio>

#include <hip/hip_hsa_ext.h>
#include <hip/hip_runtime_api.h>

#include "mori/cco/cco.hpp"
#include "mori/cco/hcu_lsa_compat.hpp"
#include "mori/utils/hip_compat.hpp"

static_assert(MORI_USE_DTK, "HCU Fabric ABI test is DTK-only");
static_assert(sizeof(hipFabricHandle_t) == 256, "DTK hipFabricHandle_t ABI changed");
static_assert(sizeof(hipMemCcoFabricHandle_compat_t) == sizeof(hipFabricHandle_t),
              "Mori HIP compatibility handle does not match DTK");
static_assert(sizeof(ccoFabricHandle_t) == sizeof(hipFabricHandle_t),
              "CCO bootstrap handle does not match DTK");
static_assert(alignof(ccoFabricHandle_t) >= alignof(hipFabricHandle_t),
              "CCO bootstrap handle alignment does not match DTK");
static_assert(static_cast<int>(hipMemHandleTypeFabricCompat) == 0x8,
              "DTK Fabric handle type ABI changed");

namespace {

constexpr unsigned long long kDtkCreateFlags =
    static_cast<unsigned long long>(hipDeviceMallocUncached);

int Probe() {
  hipMemAllocationProp prop = {};
  prop.type = hipMemAllocationTypePinned;
  prop.requestedHandleType = hipMemHandleTypeFabric;
  prop.location.type = hipMemLocationTypeDevice;
  if (hipGetDevice(&prop.location.id) != hipSuccess) return 1;
  prop.allocFlags.gpuDirectRDMACapable = 1;

  size_t runtimeGranularity = 0;
  hipError_t error = hipMemGetAllocationGranularity(
      &runtimeGranularity, &prop, hipMemAllocationGranularityRecommended);
  size_t effectiveGranularity = 0;
  if (error != hipSuccess ||
      !mori::cco::hcu::EffectiveFabricGranularity(runtimeGranularity,
                                                   &effectiveGranularity)) {
    std::fprintf(stderr, "FAIL: granularity query error=%d runtime=%zu\n",
                 static_cast<int>(error), runtimeGranularity);
    (void)hipGetLastError();
    return 1;
  }

  hipMemGenericAllocationHandle_t allocation = nullptr;
  error = hipMemCreate(&allocation, effectiveGranularity, &prop, kDtkCreateFlags);
  if (error != hipSuccess) {
    std::fprintf(stderr, "FAIL: hipMemCreate createFlags=%llu error=%d (%s)\n",
                 kDtkCreateFlags, static_cast<int>(error), hipGetErrorString(error));
    (void)hipGetLastError();
    return 1;
  }

  hipFabricHandle_t token = {};
  error = hipMemExportToShareableHandle(&token, allocation, hipMemHandleTypeFabric, 0);
  (void)hipMemRelease(allocation);
  if (error != hipSuccess) {
    std::fprintf(stderr, "FAIL: Fabric export createFlags=%llu error=%d (%s)\n",
                 kDtkCreateFlags, static_cast<int>(error), hipGetErrorString(error));
    (void)hipGetLastError();
    return 1;
  }

  std::printf(
      "PASS: SDK=DTK tokenBytes=%zu handleType=0x%x createFlags=%llu "
      "runtimeGranularity=%zu effectiveGranularity=%zu\n",
      sizeof(token), static_cast<unsigned>(hipMemHandleTypeFabric), kDtkCreateFlags,
      runtimeGranularity, effectiveGranularity);
  return 0;
}

}  // namespace

int main() {
  int deviceCount = 0;
  if (hipGetDeviceCount(&deviceCount) != hipSuccess || deviceCount == 0 ||
      hipSetDevice(0) != hipSuccess) {
    std::fprintf(stderr, "FAIL: no usable HCU device\n");
    return 1;
  }
  return Probe();
}
