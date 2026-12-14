// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <array>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

#include "mori/core/core.hpp"
#include "mori/shmem/internal.hpp"
#include "mori/shmem/shmem.hpp"
#include "mori/utils/hip_helper.hpp"
#include "mori/utils/mori_log.hpp"
#include "src/ops/dispatch_combine/chunked_sync_internal.hpp"
#include "src/ops/dispatch_combine/hcu_chunked_sync_bf16.hpp"
#include "src/ops/dispatch_combine/hcu_chunked_sync_quant_multi.hpp"
#include "src/ops/dispatch_combine/hcu_chunked_sync_quant_single.hpp"

namespace mori::moe {
namespace {

size_t CheckedBytes(std::initializer_list<size_t> factors) {
  size_t value = 1;
  for (size_t factor : factors) {
    if (factor != 0 && value > std::numeric_limits<size_t>::max() / factor)
      throw std::invalid_argument("ChunkedSync allocation size overflow");
    value *= factor;
  }
  return value;
}

mori::application::SymmMemObjPtr AllocateUncached(size_t size) {
  void* pointer = mori::shmem::ShmemExtMallocWithFlags(size, hipDeviceMallocUncached);
  if (pointer == nullptr) throw std::runtime_error("ChunkedSync symmetric allocation failed");
  HIP_RUNTIME_CHECK(hipMemset(pointer, 0, size));
  auto object = mori::shmem::ShmemQueryMemObjPtr(pointer);
  if (!object.IsValid()) throw std::runtime_error("ChunkedSync memory registration failed");
  return object;
}

template <typename T>
void AllocateDevice(T*& pointer, size_t size, int initial = 0) {
  HIP_RUNTIME_CHECK(hipMalloc(&pointer, size));
  HIP_RUNTIME_CHECK(hipMemset(pointer, initial, size));
}

}  // namespace

void EpDispatchCombineHandle::ValidateChunkedSyncConfig() const {
  const auto& config_ = config;
  const auto implementation_ = chunkedSyncImplementation;
  const auto combineMode_ = chunkedSyncCombineMode;
  auto* states = mori::shmem::ShmemStatesSingleton::GetInstance();
  if (states->status != mori::shmem::ShmemStatesStatus::Initialized ||
      states->bootStates == nullptr || states->bootStates->bootNet == nullptr ||
      states->rdmaStates == nullptr || states->rdmaStates->commContext == nullptr)
    throw std::invalid_argument("ChunkedSync requires initialized SHMEM and RDMA");

  auto* bootstrap = states->bootStates->bootNet;
  std::array<int, 22> layout = {
      {config_.worldSize,
       config_.gpuPerNode,
       config_.maxNumInpTokenPerRank,
       config_.numExpertPerRank,
       config_.numExpertPerToken,
       config_.hiddenDim,
       config_.scaleDim,
       config_.scaleTypeSize,
       config_.chunkSize,
       config_.numQpPerPe,
       static_cast<int>(config_.dispatchQuantType),
       static_cast<int>(config_.quantType),
       static_cast<int>(config_.combineZeroCopy),
       config_.maxTokenTypeSize,
       static_cast<int>(config_.rank == bootstrap->GetLocalRank()),
       static_cast<int>(config_.worldSize == bootstrap->GetWorldSize()),
       config_.blockNum,
       config_.rdmaBlockNum,
       config_.warpNumPerBlock,
       static_cast<int>(config_.numQpPerPe > 0 &&
                        config_.numQpPerPe <= mori::shmem::ShmemNumQpPerPe()),
       static_cast<int>(combineMode_),
       static_cast<int>(implementation_)}};
  std::vector<int> peerLayouts(layout.size() * bootstrap->GetWorldSize());
  bootstrap->Allgather(layout.data(), peerLayouts.data(), sizeof(layout));
  for (int peer = 0; peer < bootstrap->GetWorldSize(); ++peer) {
    const auto begin = peerLayouts.begin() + static_cast<size_t>(peer) * layout.size();
    if (!std::equal(layout.begin(), layout.end(), begin))
      throw std::invalid_argument("ChunkedSync configuration must agree across all PEs");
  }

  if (config_.rank != bootstrap->GetLocalRank() || config_.worldSize != bootstrap->GetWorldSize())
    throw std::invalid_argument("ChunkedSync rank/world size must match SHMEM bootstrap");

  const bool bf16 = config_.dispatchQuantType == DispatchQuantType::None;
  if (config_.gpuPerNode <= 0 || config_.gpuPerNode > 64 ||
      !mori::core::IsPowerOf2(config_.gpuPerNode) || config_.worldSize <= config_.gpuPerNode ||
      config_.worldSize % config_.gpuPerNode != 0 || config_.rank < 0 ||
      config_.worldSize / config_.gpuPerNode > 64 || config_.rank >= config_.worldSize ||
      config_.maxNumInpTokenPerRank <= 0 || config_.numExpertPerRank <= 0 ||
      config_.numExpertPerToken <= 0 || config_.numExpertPerToken >= 64 ||
      config_.maxTokenTypeSize < 2 || config_.quantType != QuantType::None ||
      config_.numQpPerPe <= 0 || config_.numQpPerPe > mori::shmem::ShmemNumQpPerPe() ||
      config_.blockNum <= 1 || config_.blockNum > INT_MAX / 16 || config_.rdmaBlockNum <= 0 ||
      config_.rdmaBlockNum >= config_.blockNum ||
      (config_.warpNumPerBlock != 8 && config_.warpNumPerBlock != 16))
    throw std::invalid_argument("invalid ChunkedSync common configuration");

  if (bf16) {
    if (config_.scaleDim != 0 || config_.scaleTypeSize != 0 || config_.hiddenDim <= 0 ||
        config_.hiddenDim % 8 != 0)
      throw std::invalid_argument(
          "BF16 ChunkedSync requires scale_dim=0, scale_type_size=0, and aligned hidden_dim");
  } else {
    if (config_.chunkSize != 32 || config_.scaleTypeSize != sizeof(float) ||
        (config_.scaleDim != 1 && config_.scaleDim != config_.hiddenDim / 128) ||
        static_cast<int>(config_.dispatchQuantType) < 1 ||
        static_cast<int>(config_.dispatchQuantType) > 4)
      throw std::invalid_argument("invalid quantized ChunkedSync configuration");
    switch (config_.hiddenDim) {
      case 2048:
      case 2560:
      case 3072:
      case 4096:
      case 5120:
      case 6144:
      case 7168:
      case 8192:
        break;
      default:
        throw std::invalid_argument("unsupported ChunkedSync hidden_dim");
    }
  }

  auto boundedProduct = [](std::initializer_list<size_t> factors) {
    size_t value = 1;
    for (size_t factor : factors) {
      if (factor > static_cast<size_t>(INT_MAX) / value)
        throw std::invalid_argument("ChunkedSync int32 index capacity overflow");
      value *= factor;
    }
  };
  const size_t w = config_.worldSize;
  const size_t m = config_.maxNumInpTokenPerRank;
  const size_t n = w / config_.gpuPerNode;
  const size_t k = config_.numExpertPerToken;
  boundedProduct({w, w, static_cast<size_t>(config_.numExpertPerRank), m});
  boundedProduct({n, m, k});
  boundedProduct({m, k});
  boundedProduct({m, 4});
  if (m > static_cast<size_t>(INT_MAX - 31))
    throw std::invalid_argument("ChunkedSync chunk count overflow");
}

void EpDispatchCombineHandle::InitializeChunkedSyncBuffers() {
  const auto& config_ = config;
  const auto combineMode_ = chunkedSyncCombineMode;
  auto& staging_ = shmemStagingTokMemObj;
  auto& dispatchInput_ = shmemDispatchInpTokMemObj;
  auto& combineTransport_ = shmemCombineInpTokMemObj;
  auto& combineOutput_ = shmemCombineOutTokMemObj;
  auto& packedX_ = standardPackedRecvXMemObj;
  auto& packedScales_ = standardPackedRecvScalesMemObj;
  auto& packedSrcInfo_ = standardPackedRecvSrcInfoMemObj;
  auto& packedCount_ = standardPackedRecvCountMemObj;
  auto& combineInput_ = standardCombineInputXMemObj;
  auto& combineUncachedInput_ = standardCombineUncachedInputXMemObj;
  auto& dispatchSync_ = standardDispatchSyncMemObj;
  auto& crossDeviceBarrier_ = crossDeviceBarrierMemObj;
  auto& chunkFlags_ = interNodeChunkFlagMemObj;
  auto& dispatchDestMap_ = dispDestTokIdMap;
  auto& interNodeDispatchDestMap_ = interNodeDispDestTokIdMap;
  auto& combineChunkFlags_ = interNodeChunkFlagCombine;
  auto& interNodeBlockBarrier_ = interNodeBlocksBarrier;
  auto& crossDeviceBarrierFlag_ = crossDeviceBarrierFlag;
  const size_t w = config_.worldSize;
  const size_t m = config_.maxNumInpTokenPerRank;
  const size_t n = w / config_.gpuPerNode;
  const size_t e = config_.numExpertPerRank;
  const size_t h = config_.hiddenDim;
  const size_t k = config_.numExpertPerToken;
  const size_t scales = config_.scaleDim;
  const size_t capacity = w * m;
  const size_t expertRows = e * capacity;
  const size_t chunks = (m + 31) / 32;
  const bool bf16 = config_.dispatchQuantType == DispatchQuantType::None;
  const size_t packedElementBytes = bf16 ? sizeof(hip_bfloat16) : sizeof(uint8_t);
  const size_t record = (h + 8 * k + 4 * scales + 4 + 15) / 16 * 16;

  try {
    if (!bf16) {
      staging_ = AllocateUncached(CheckedBytes({m, record}));
      dispatchInput_ = AllocateUncached(CheckedBytes({n, m, record}));
      combineTransport_ = AllocateUncached(CheckedBytes({2, n, m, h, sizeof(hip_bfloat16)}));
      combineOutput_ =
          mori::shmem::ShmemHipMallocMemObj(CheckedBytes({m, h, sizeof(hip_bfloat16)}));
    }
    packedX_ = AllocateUncached(CheckedBytes({expertRows, h, packedElementBytes}));
    if (!bf16) packedScales_ = AllocateUncached(CheckedBytes({expertRows, scales, sizeof(float)}));
    packedSrcInfo_ = AllocateUncached(CheckedBytes({expertRows, sizeof(index_t)}));
    packedCount_ = AllocateUncached(CheckedBytes({e, sizeof(int)}));
    if (bf16 || combineMode_ != ChunkedSyncCombineMode::Uncached) {
      combineInput_ =
          mori::shmem::ShmemHipMallocMemObj(CheckedBytes({expertRows, h, sizeof(hip_bfloat16)}));
      if (combineMode_ == ChunkedSyncCombineMode::CopyToUncached)
        combineUncachedInput_ =
            AllocateUncached(CheckedBytes({expertRows, h, sizeof(hip_bfloat16)}));
    } else {
      combineInput_ = AllocateUncached(CheckedBytes({expertRows, h, sizeof(hip_bfloat16)}));
    }
    if (!bf16) {
      dispatchSync_ = AllocateUncached(CheckedBytes({w, sizeof(int)}));
      crossDeviceBarrier_ = AllocateUncached(CheckedBytes({w, sizeof(uint64_t)}));
      chunkFlags_ = AllocateUncached(CheckedBytes({n, chunks + 1, sizeof(uint64_t)}));
      AllocateDevice(dispatchDestMap_, CheckedBytes({m, k, sizeof(index_t)}), -1);
      AllocateDevice(interNodeDispatchDestMap_, CheckedBytes({n, m, k, sizeof(index_t)}), -1);
      AllocateDevice(combineChunkFlags_, CheckedBytes({n, chunks, sizeof(index_t)}));
      AllocateDevice(interNodeBlockBarrier_, sizeof(uint32_t));
      AllocateDevice(crossDeviceBarrierFlag_, sizeof(uint64_t));
    }
  } catch (...) {
    FinalizeChunkedSyncBuffers();
    throw;
  }

  if ((!bf16 && !combineOutput_.IsValid()) || !combineInput_.IsValid()) {
    FinalizeChunkedSyncBuffers();
    throw std::runtime_error("ChunkedSync cached symmetric allocation failed");
  }
  standardPackedRecvX = packedX_->localPtr;
  standardPackedRecvScales = packedScales_.IsValid() ? packedScales_->localPtr : nullptr;
  standardPackedRecvCount = static_cast<int*>(packedCount_->localPtr);
  standardPackedRecvSrcInfo = static_cast<int*>(packedSrcInfo_->localPtr);
  standardCombineInputX = combineInput_->localPtr;
}

void EpDispatchCombineHandle::FinalizeChunkedSyncBuffers() {
  const auto& config_ = config;
  const auto combineMode_ = chunkedSyncCombineMode;
  auto& staging_ = shmemStagingTokMemObj;
  auto& dispatchInput_ = shmemDispatchInpTokMemObj;
  auto& combineTransport_ = shmemCombineInpTokMemObj;
  auto& combineOutput_ = shmemCombineOutTokMemObj;
  auto& packedX_ = standardPackedRecvXMemObj;
  auto& packedScales_ = standardPackedRecvScalesMemObj;
  auto& packedSrcInfo_ = standardPackedRecvSrcInfoMemObj;
  auto& packedCount_ = standardPackedRecvCountMemObj;
  auto& combineInput_ = standardCombineInputXMemObj;
  auto& combineUncachedInput_ = standardCombineUncachedInputXMemObj;
  auto& dispatchSync_ = standardDispatchSyncMemObj;
  auto& crossDeviceBarrier_ = crossDeviceBarrierMemObj;
  auto& chunkFlags_ = interNodeChunkFlagMemObj;
  auto& dispatchDestMap_ = dispDestTokIdMap;
  auto& interNodeDispatchDestMap_ = interNodeDispDestTokIdMap;
  auto& combineChunkFlags_ = interNodeChunkFlagCombine;
  auto& interNodeBlockBarrier_ = interNodeBlocksBarrier;
  auto& crossDeviceBarrierFlag_ = crossDeviceBarrierFlag;
  auto symmetricFree = [](mori::application::SymmMemObjPtr& object) {
    if (object.IsValid()) {
      mori::shmem::ShmemFree(object->localPtr);
      object = {};
    }
  };
  auto cachedFree = [](mori::application::SymmMemObjPtr& object) {
    if (object.IsValid()) {
      mori::shmem::ShmemHipFreeMemObj(object->localPtr);
      object = {};
    }
  };
  const bool quantized = config_.dispatchQuantType != DispatchQuantType::None;
  if (quantized) {
    symmetricFree(staging_);
    symmetricFree(dispatchInput_);
    symmetricFree(combineTransport_);
    cachedFree(combineOutput_);
  }
  symmetricFree(packedX_);
  symmetricFree(packedScales_);
  symmetricFree(packedSrcInfo_);
  symmetricFree(packedCount_);
  if (combineInput_.IsValid()) {
    if (config_.dispatchQuantType != DispatchQuantType::None &&
        combineMode_ == ChunkedSyncCombineMode::Uncached)
      symmetricFree(combineInput_);
    else
      cachedFree(combineInput_);
  }
  symmetricFree(combineUncachedInput_);
  if (quantized) {
    symmetricFree(dispatchSync_);
    symmetricFree(crossDeviceBarrier_);
    symmetricFree(chunkFlags_);
  }
  auto deviceFree = [](auto*& pointer) {
    if (pointer != nullptr) {
      HIP_RUNTIME_CHECK(hipFree(pointer));
      pointer = nullptr;
    }
  };
  if (quantized) {
    deviceFree(dispatchDestMap_);
    deviceFree(interNodeDispatchDestMap_);
    deviceFree(combineChunkFlags_);
    deviceFree(interNodeBlockBarrier_);
    deviceFree(crossDeviceBarrierFlag_);
  }
  standardPackedRecvX = standardPackedRecvScales = standardCombineInputX = nullptr;
  standardPackedRecvCount = standardPackedRecvSrcInfo = nullptr;
  standardPackedRecvLayoutRange = nullptr;
}

namespace {
ChunkedSyncBf16Args MakeBf16Args(EpDispatchCombineHandle& handle, int rdmaBlockNum) {
  ChunkedSyncBf16Args args;
  args.config = handle.config;
  args.rdmaBlockNum = rdmaBlockNum;
  args.curRankNumToken = handle.curRankNumToken;
  args.tokenIndices = handle.tokenIndices;
  args.inpTokenBuf = static_cast<hip_bfloat16*>(handle.inpTokenBuf);
  args.weightsBuf = handle.weightsBuf;
  args.shmemDispatchInpTokMemObj = handle.shmemDispatchInpTokMemObj;
  args.shmemCombineInpTokMemObj = handle.shmemCombineInpTokMemObj;
  args.shmemDispatchOutTokMemObj = handle.shmemDispatchOutTokMemObj;
  args.shmemCombineOutTokMemObj = handle.shmemCombineOutTokMemObj;
  args.shmemStagingTokMemObj = handle.shmemStagingTokMemObj;
  args.shmemDispatchOutWeightsMemObj = handle.shmemDispatchOutWeightsMemObj;
  args.shmemOutIndicesMemObj = handle.shmemOutIndicesMemObj;
  args.recvTokenNumMemObj = handle.recvTokenNumMemObj;
  args.dispTokOffsetMemObj = handle.dispTokOffsetMemObj;
  args.dispTokIdToSrcTokIdMemObj = handle.dispTokIdToSrcTokIdMemObj;
  args.crossDeviceBarrierMemObj = handle.crossDeviceBarrierMemObj;
  args.interNodeChunkFlagMemObj = handle.interNodeChunkFlagMemObj;
  args.nodeRecvTokenNumMemObj = handle.nodeRecvTokenNumMemObj;
  args.dispatchGridBarrier = handle.dispatchGridBarrier;
  args.combineGridBarrier = handle.combineGridBarrier;
  args.destPeTokenCounter = handle.destPeTokenCounter;
  args.dispDestTokIdMap = handle.dispDestTokIdMap;
  args.totalRecvTokenNum = handle.totalRecvTokenNum;
  args.crossDeviceBarrierFlag = handle.crossDeviceBarrierFlag;
  args.blockFlagCounter = handle.blockFlagCounter;
  args.interNodeBlocksBarrier = handle.interNodeBlocksBarrier;
  args.interNodeDispDestTokIdMap = handle.interNodeDispDestTokIdMap;
  args.interNodeChunkFlagCombine = handle.interNodeChunkFlagCombine;
  args.interNodeDispSendMap = handle.interNodeDispSendMap;
  args.dispTokToEpSlotMap = handle.dispTokToEpSlotMap;
  args.standardPackedRecvX = handle.standardPackedRecvX;
  args.standardPackedRecvCount = handle.standardPackedRecvCount;
  args.standardPackedRecvSrcInfo = handle.standardPackedRecvSrcInfo;
  return args;
}
}  // namespace

void EpDispatchCombineHandle::LaunchChunkedSyncDispatch(int blockNum, int rdmaBlockNum,
                                                        int warpPerBlock, hipStream_t stream,
                                                        int hiddenDim) {
  auto& handle = *this;
  const auto& config_ = config;
  const auto implementation_ = chunkedSyncImplementation;
  const auto cuCount_ = chunkedSyncCuCount;
  auto& staging_ = shmemStagingTokMemObj;
  auto& dispatchInput_ = shmemDispatchInpTokMemObj;
  auto& chunkFlags_ = interNodeChunkFlagMemObj;
  auto& dispatchSync_ = standardDispatchSyncMemObj;
  auto& packedX_ = standardPackedRecvXMemObj;
  auto& packedScales_ = standardPackedRecvScalesMemObj;
  auto& packedCount_ = standardPackedRecvCountMemObj;
  auto& packedSrcInfo_ = standardPackedRecvSrcInfoMemObj;
  auto& dispatchDestMap_ = dispDestTokIdMap;
  auto& interNodeDispatchDestMap_ = interNodeDispDestTokIdMap;
  auto& crossDeviceBarrierFlag_ = crossDeviceBarrierFlag;
  const int blocks = blockNum > 0 ? blockNum : config_.blockNum;
  const int rdmaBlocks = rdmaBlockNum > 0 ? rdmaBlockNum : config_.rdmaBlockNum;
  const int warps = warpPerBlock > 0 ? warpPerBlock : config_.warpNumPerBlock;
  const int threads = warps * warpSize;
  const int actualHidden = hiddenDim > 0 ? hiddenDim : config_.hiddenDim;
  if (handle.inputType != HIP_R_16BF || handle.inpTokenBuf == nullptr ||
      handle.tokenIndices == nullptr || handle.weightsBuf == nullptr ||
      handle.curRankNumToken <= 0 || handle.curRankNumToken > config_.maxNumInpTokenPerRank ||
      actualHidden != config_.hiddenDim)
    throw std::invalid_argument("invalid ChunkedSync Dispatch inputs");

  if (config_.dispatchQuantType == DispatchQuantType::None) {
    hcu::chunkedSyncBf16::LaunchDispatch(MakeBf16Args(handle, rdmaBlocks), dim3(blocks),
                                         dim3(threads), stream);
    return;
  }
  const int groupSize = config_.scaleDim == 1 ? 0 : 128;
  if (implementation_ != ChunkedSyncImplementation::MultiChunk) {
    if (threads != 512)
      throw std::invalid_argument("single-chunk Dispatch requires 512 threads per block");
    const bool overlap = implementation_ == ChunkedSyncImplementation::SingleChunkDispatchOverlap;
    if (overlap && blocks > cuCount_)
      throw std::invalid_argument("overlap Dispatch grid exceeds device CU count");
    hcu::chunkedSyncQuantSingle::LaunchDispatchChunkedSyncPipeline(
        config_.rank, config_.worldSize, config_.gpuPerNode, config_.hiddenDim, config_.scaleDim,
        config_.maxNumInpTokenPerRank, config_.numExpertPerRank, config_.numExpertPerToken,
        rdmaBlocks, handle.curRankNumToken, static_cast<int>(config_.dispatchQuantType), groupSize,
        config_.scaleTypeSize, static_cast<hip_bfloat16*>(handle.inpTokenBuf), handle.tokenIndices,
        handle.weightsBuf, dispatchDestMap_, interNodeDispatchDestMap_, crossDeviceBarrierFlag_,
        staging_, dispatchInput_, chunkFlags_, dispatchSync_, packedX_, packedScales_, packedCount_,
        packedSrcInfo_, overlap, dim3(blocks), dim3(threads), stream);
  } else {
    hcu::chunkedSyncQuantMulti::LaunchDispatchChunkedSyncPipeline(
        config_.rank, config_.worldSize, config_.gpuPerNode, config_.hiddenDim, config_.scaleDim,
        config_.maxNumInpTokenPerRank, config_.numExpertPerRank, config_.numExpertPerToken,
        rdmaBlocks, handle.curRankNumToken, config_.numQpPerPe,
        static_cast<int>(config_.dispatchQuantType), groupSize, config_.scaleTypeSize,
        static_cast<hip_bfloat16*>(handle.inpTokenBuf), handle.tokenIndices, handle.weightsBuf,
        dispatchDestMap_, interNodeDispatchDestMap_, crossDeviceBarrierFlag_, staging_,
        dispatchInput_, chunkFlags_, dispatchSync_, packedX_, packedScales_, packedCount_,
        packedSrcInfo_, dim3(blocks), dim3(threads), config_.chunkSize, stream);
  }
}

void EpDispatchCombineHandle::LaunchChunkedSyncCombine(int blockNum, int rdmaBlockNum,
                                                       int warpPerBlock, hipStream_t stream,
                                                       int hiddenDim) {
  auto& handle = *this;
  const auto& config_ = config;
  const auto implementation_ = chunkedSyncImplementation;
  const auto combineMode_ = chunkedSyncCombineMode;
  const auto cuCount_ = chunkedSyncCuCount;
  auto& dispatchInput_ = shmemDispatchInpTokMemObj;
  auto& combineTransport_ = shmemCombineInpTokMemObj;
  auto& combineOutput_ = shmemCombineOutTokMemObj;
  auto& packedCount_ = standardPackedRecvCountMemObj;
  auto& combineInput_ = standardCombineInputXMemObj;
  auto& combineUncachedInput_ = standardCombineUncachedInputXMemObj;
  auto& crossDeviceBarrier_ = crossDeviceBarrierMemObj;
  auto& chunkFlags_ = interNodeChunkFlagMemObj;
  auto& dispatchDestMap_ = dispDestTokIdMap;
  auto& interNodeDispatchDestMap_ = interNodeDispDestTokIdMap;
  auto& combineChunkFlags_ = interNodeChunkFlagCombine;
  auto& interNodeBlockBarrier_ = interNodeBlocksBarrier;
  auto& crossDeviceBarrierFlag_ = crossDeviceBarrierFlag;
  const int blocks = blockNum > 0 ? blockNum : config_.blockNum;
  const int rdmaBlocks = rdmaBlockNum > 0 ? rdmaBlockNum : config_.rdmaBlockNum;
  const int warps = warpPerBlock > 0 ? warpPerBlock : config_.warpNumPerBlock;
  const int threads = warps * warpSize;
  const int actualHidden = hiddenDim > 0 ? hiddenDim : config_.hiddenDim;
  if (handle.inputType != HIP_R_16BF || handle.tokenIndices == nullptr ||
      handle.weightsBuf == nullptr || handle.curRankNumToken <= 0 ||
      handle.curRankNumToken > config_.maxNumInpTokenPerRank || actualHidden != config_.hiddenDim)
    throw std::invalid_argument("invalid ChunkedSync Combine inputs");
  if (blocks > cuCount_)
    throw std::invalid_argument("ChunkedSync Combine grid exceeds device CU count");

  if (config_.dispatchQuantType == DispatchQuantType::None) {
    auto args = MakeBf16Args(handle, rdmaBlocks);
    args.standardPackedRecvX = combineInput_->localPtr;
    hcu::chunkedSyncBf16::LaunchCombine(args, dim3(blocks), dim3(threads), stream);
    return;
  }
  if (implementation_ != ChunkedSyncImplementation::MultiChunk) {
    hcu::chunkedSyncQuantSingle::LaunchCombineChunkedSyncPipeline(
        config_.rank, config_.worldSize, config_.gpuPerNode, config_.hiddenDim, config_.scaleDim,
        config_.maxNumInpTokenPerRank, config_.numExpertPerRank, config_.numExpertPerToken,
        rdmaBlocks, handle.curRankNumToken, handle.tokenIndices, handle.weightsBuf,
        dispatchDestMap_, interNodeDispatchDestMap_, combineChunkFlags_, crossDeviceBarrierFlag_,
        combineMode_, combineInput_, combineUncachedInput_, dispatchInput_, combineTransport_,
        combineOutput_, chunkFlags_, crossDeviceBarrier_, packedCount_, dim3(blocks), dim3(threads),
        stream);
  } else {
    hcu::chunkedSyncQuantMulti::LaunchCombineChunkedSyncPipeline(
        config_.rank, config_.worldSize, config_.gpuPerNode, config_.hiddenDim, config_.scaleDim,
        config_.maxNumInpTokenPerRank, config_.numExpertPerRank, config_.numExpertPerToken,
        rdmaBlocks, handle.curRankNumToken, config_.numQpPerPe, handle.tokenIndices,
        handle.weightsBuf, dispatchDestMap_, interNodeDispatchDestMap_, combineChunkFlags_,
        interNodeBlockBarrier_, crossDeviceBarrierFlag_, combineMode_, combineInput_,
        combineUncachedInput_, dispatchInput_, combineTransport_, combineOutput_, chunkFlags_,
        crossDeviceBarrier_, packedCount_, dim3(blocks), dim3(threads), config_.chunkSize, stream);
  }
}

}  // namespace mori::moe
