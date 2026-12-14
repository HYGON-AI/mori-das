// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <infiniband/verbs.h>

namespace mori {
namespace application {

// Some vendor rdma-core packages expose 17-bit LIDs in the verbs ABI.
// Keep MORI's serialized 32-bit LID while using the installed ABI at its edges.
inline uint32_t VerbsLidToUint32(decltype(ibv_port_attr{}.lid) lid) {
#ifdef _SHCA_17B_TYPES_H
  return u17_to_32(lid);
#else
  return lid;
#endif
}

inline auto Uint32ToVerbsLid(uint32_t lid) -> decltype(ibv_ah_attr{}.dlid) {
#ifdef _SHCA_17B_TYPES_H
  return u32_to_17(lid);
#else
  return lid;
#endif
}

}  // namespace application
}  // namespace mori
