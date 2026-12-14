// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

// Single-chunk ChunkedSync host pipeline declarations.
#pragma once

#include "mori/ops/dispatch_combine/dispatch_combine.hpp"

namespace mori::moe::hcu::chunkedSyncQuantSingle {

void LaunchDispatchChunkedSyncPipeline(
    int rank, int worldSize, int gpuPerNode, int hiddenDim, int scaleDim, int maxNumInpTokenPerRank,
    int numExpertPerRank, int numExpertPerToken, int rdmaBlockNum, int curRankNumToken,
    int dispatchQuantType, int quantGroupSize, int scaleTypeSize, hip_bfloat16* inpTokenBuf,
    index_t* tokenIndices, float* weightsBuf, index_t* dispDestTokIdMap,
    index_t* interNodeDispDestTokIdMap, uint64_t* crossDeviceBarrierFlag,
    mori::application::SymmMemObjPtr shmemStagingTokMemObj,
    mori::application::SymmMemObjPtr shmemDispatchInpTokMemObj,
    mori::application::SymmMemObjPtr interNodeChunkFlagMemObj,
    mori::application::SymmMemObjPtr standardDispatchSyncMemObj,
    mori::application::SymmMemObjPtr standardPackedRecvXMemObj,
    mori::application::SymmMemObjPtr standardPackedRecvScalesMemObj,
    mori::application::SymmMemObjPtr standardPackedRecvCountMemObj,
    mori::application::SymmMemObjPtr standardPackedRecvSrcInfoMemObj, bool enableDispatchOverlap,
    dim3 grid, dim3 block, hipStream_t stream);

void LaunchCombineChunkedSyncPipeline(
    int rank, int worldSize, int gpuPerNode, int hiddenDim, int scaleDim, int maxNumInpTokenPerRank,
    int numExpertPerRank, int numExpertPerToken, int rdmaBlockNum, int curRankNumToken,
    const index_t* tokenIndices, const float* topkWeights, index_t* dispDestTokIdMap,
    index_t* interNodeDispDestTokIdMap, index_t* interNodeChunkFlagCombine,
    uint64_t* crossDeviceBarrierFlag, ChunkedSyncCombineMode combineMode,
    mori::application::SymmMemObjPtr standardCombineInputXMemObj,
    mori::application::SymmMemObjPtr standardCombineUncachedInputXMemObj,
    mori::application::SymmMemObjPtr shmemDispatchInpTokMemObj,
    mori::application::SymmMemObjPtr shmemCombineInpTokMemObj,
    mori::application::SymmMemObjPtr shmemCombineOutTokMemObj,
    mori::application::SymmMemObjPtr interNodeChunkFlagMemObj,
    mori::application::SymmMemObjPtr crossDeviceBarrierMemObj,
    mori::application::SymmMemObjPtr standardPackedRecvCountMemObj, dim3 grid, dim3 block,
    hipStream_t stream);

}  // namespace mori::moe::hcu::chunkedSyncQuantSingle
