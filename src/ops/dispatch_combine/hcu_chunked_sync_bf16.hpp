// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include "src/ops/dispatch_combine/chunked_sync_internal.hpp"

namespace mori {
namespace moe {
namespace hcu {
namespace chunkedSyncBf16 {

// Historical, all-BF16 StandardMoE pipeline. Both launchers intentionally
// include their convert kernel so this path remains isolated end-to-end from
// the later direct-packed and quantized implementations.
void LaunchDispatch(ChunkedSyncBf16Args args, dim3 grid, dim3 block, hipStream_t stream);

void LaunchCombine(ChunkedSyncBf16Args args, dim3 grid, dim3 block, hipStream_t stream);

}  // namespace chunkedSyncBf16
}  // namespace hcu
}  // namespace moe
}  // namespace mori
