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
