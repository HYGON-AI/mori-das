// Copyright © Advanced Micro Devices, Inc. All rights reserved.
//
// MIT License
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

// Adapted from ROCm/MORI InterNodeV1LL at commit
// 13ec475cf7503453bf2e236799b57e0b6c3429e8. See THIRD_PARTY_NOTICES.md.

#pragma once

#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include "mori/ops/dispatch_combine/dispatch_combine.hpp"

namespace mori::moe {

struct ChunkedSyncBf16Args {
  EpDispatchCombineConfig config;
  int rdmaBlockNum{-1};
  index_t curRankNumToken{0};
  index_t* tokenIndices{nullptr};
  hip_bfloat16* inpTokenBuf{nullptr};
  float* weightsBuf{nullptr};

  mori::application::SymmMemObjPtr shmemDispatchInpTokMemObj;
  mori::application::SymmMemObjPtr shmemCombineInpTokMemObj;
  mori::application::SymmMemObjPtr shmemDispatchOutTokMemObj;
  mori::application::SymmMemObjPtr shmemCombineOutTokMemObj;
  mori::application::SymmMemObjPtr shmemStagingTokMemObj;
  mori::application::SymmMemObjPtr shmemDispatchOutWeightsMemObj;
  mori::application::SymmMemObjPtr shmemOutIndicesMemObj;
  mori::application::SymmMemObjPtr recvTokenNumMemObj;
  mori::application::SymmMemObjPtr dispTokOffsetMemObj;
  mori::application::SymmMemObjPtr dispTokIdToSrcTokIdMemObj;
  mori::application::SymmMemObjPtr crossDeviceBarrierMemObj;
  mori::application::SymmMemObjPtr interNodeChunkFlagMemObj;
  mori::application::SymmMemObjPtr nodeRecvTokenNumMemObj;

  uint32_t* dispatchGridBarrier{nullptr};
  uint32_t* combineGridBarrier{nullptr};
  index_t* destPeTokenCounter{nullptr};
  index_t* dispDestTokIdMap{nullptr};
  index_t* totalRecvTokenNum{nullptr};
  uint64_t* crossDeviceBarrierFlag{nullptr};
  index_t* blockFlagCounter{nullptr};
  uint32_t* interNodeBlocksBarrier{nullptr};
  index_t* interNodeDispDestTokIdMap{nullptr};
  index_t* interNodeChunkFlagCombine{nullptr};
  index_t* interNodeDispSendMap{nullptr};
  uint64_t* dispTokToEpSlotMap{nullptr};

  void* standardPackedRecvX{nullptr};
  int* standardPackedRecvCount{nullptr};
  int* standardPackedRecvSrcInfo{nullptr};
};

}  // namespace mori::moe
