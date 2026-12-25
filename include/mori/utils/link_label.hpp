// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT
#pragma once

#include <cstdlib>

// Display names only. Backend enums, wire identifiers and sysfs names stay stable.
#if MORI_USE_DTK
#define MORI_LINK_NAME "HSL"
#define MORI_LINK_KEY "hsl"
#else
#define MORI_LINK_NAME "XGMI"
#define MORI_LINK_KEY "xgmi"
#endif

namespace mori {
inline const char* LinkEnv(const char* name, const char* legacy) {
  const char* value = std::getenv(name);
  return value ? value : std::getenv(legacy);
}
}  // namespace mori
