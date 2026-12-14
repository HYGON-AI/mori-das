// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

namespace mori::moe {

enum class DispatchQuantType {
  None = 0,
  Int8 = 1,
  Fp8E4M3 = 2,
  Fp8Ue8M0 = 3,
  Fp8E5M2 = 4,
};

enum class ChunkedSyncImplementation {
  SingleChunk = 0,
  SingleChunkDispatchOverlap = 1,
  MultiChunk = 2,
};

enum class ChunkedSyncCombineMode {
  L2Flush = 0,
  CopyToUncached = 1,
  Uncached = 2,
};

}  // namespace mori::moe
