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

/*

  用于 Token 数 不够 max_token_per_rank 时，节省 WQE 下发开销

*/

#include "src/ops/dispatch_combine/hcu_chunked_sync_quant_single.hpp"

#include <hip/hip_bfloat16.h>
#include <hip/hip_fp8.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

#include "mori/core/core.hpp"
#include "mori/shmem/shmem.hpp"
#include "src/ops/dispatch_combine/hcu_chunked_sync_quant.hpp"

namespace mori {
namespace moe {
namespace hcu {
namespace chunkedSyncQuantSingle {

constexpr int kWarpSize = 64;
constexpr int kQuantDispatchAlignBytes = 16;

using chunked_sync_quant::CalculateScale;
using chunked_sync_quant::kQuantFp8E4M3;
using chunked_sync_quant::kQuantFp8E5M2;
using chunked_sync_quant::kQuantFp8Ue8M0;
using chunked_sync_quant::kQuantGroupSize;
using chunked_sync_quant::kQuantInt8;
using chunked_sync_quant::PackQuantizedValues;
using chunked_sync_quant::WarpReduceMax;

#define NUM_WAIT_CYCLES_TIMES_64 16

template <int kThreadsPerBlock, int kUnroll>
__forceinline__ __device__ void CopyInt4Range(const int4* source, int4* destination, int begin,
                                              int end, int threadId) {
  if constexpr (kUnroll == 1) {
    for (int i = begin + threadId; i < end; i += kThreadsPerBlock) {
      destination[i] = source[i];
    }
  } else if constexpr (kUnroll == 2) {
    for (int i = begin + threadId; i < end; i += kThreadsPerBlock * 2) {
      const int idx0 = i;
      const int idx1 = i + kThreadsPerBlock;
      int4 value0;
      int4 value1;
      if (idx0 < end) value0 = source[idx0];
      if (idx1 < end) value1 = source[idx1];
      if (idx0 < end) destination[idx0] = value0;
      if (idx1 < end) destination[idx1] = value1;
    }
  } else if constexpr (kUnroll == 4) {
    for (int i = begin + threadId; i < end; i += kThreadsPerBlock * 4) {
      const int idx0 = i;
      const int idx1 = i + kThreadsPerBlock;
      const int idx2 = i + kThreadsPerBlock * 2;
      const int idx3 = i + kThreadsPerBlock * 3;
      int4 value0;
      int4 value1;
      int4 value2;
      int4 value3;
      if (idx0 < end) value0 = source[idx0];
      if (idx1 < end) value1 = source[idx1];
      if (idx2 < end) value2 = source[idx2];
      if (idx3 < end) value3 = source[idx3];
      if (idx0 < end) destination[idx0] = value0;
      if (idx1 < end) destination[idx1] = value1;
      if (idx2 < end) destination[idx2] = value2;
      if (idx3 < end) destination[idx3] = value3;
    }
  }
}

template <int kThreadsPerBlock, int kUnroll>
__launch_bounds__(kThreadsPerBlock, 1) __global__
    void Bf16PackedValidRowCopyKernel(int hiddenDim, int maxTokensPerExpert, int numExpertPerRank,
                                      const int* packedRecvCount, const hip_bfloat16* source,
                                      hip_bfloat16* destination) {
  constexpr size_t kElementsPerVector = sizeof(int4) / sizeof(hip_bfloat16);
  const int rowVectorCount = hiddenDim / static_cast<int>(kElementsPerVector);
  const int threadId = static_cast<int>(threadIdx.x);

  int totalRows = 0;
  for (int expert = 0; expert < numExpertPerRank; ++expert) {
    totalRows += packedRecvCount[expert];
  }

  for (int task = static_cast<int>(blockIdx.x); task < totalRows;
       task += static_cast<int>(gridDim.x)) {
    int prefix = 0;
    int targetExpert = -1;
    int targetSlot = 0;
    for (int expert = 0; expert < numExpertPerRank; ++expert) {
      const int count = packedRecvCount[expert];
      if (task < prefix + count) {
        targetExpert = expert;
        targetSlot = task - prefix;
        break;
      }
      prefix += count;
    }
    if (targetExpert < 0) continue;

    const size_t row = static_cast<size_t>(targetExpert) * static_cast<size_t>(maxTokensPerExpert) +
                       static_cast<size_t>(targetSlot);
    const auto* rowSource = reinterpret_cast<const int4*>(source + row * hiddenDim);
    auto* rowDestination = reinterpret_cast<int4*>(destination + row * hiddenDim);
    CopyInt4Range<kThreadsPerBlock, kUnroll>(rowSource, rowDestination, 0, rowVectorCount,
                                             threadId);
  }
}

constexpr size_t QuantDispatchXferBytes(int hiddenDim, int scaleDim, int numExpertPerToken) {
  const size_t payloadBytes = static_cast<size_t>(hiddenDim) +
                              static_cast<size_t>(numExpertPerToken) * sizeof(index_t) +
                              static_cast<size_t>(numExpertPerToken) * sizeof(float) +
                              static_cast<size_t>(scaleDim) * sizeof(float) + sizeof(index_t);
  return (payloadBytes + kQuantDispatchAlignBytes - 1) / kQuantDispatchAlignBytes *
         kQuantDispatchAlignBytes;
}

template <int kHidden, int kThreadsPerBlock, int kQuantType, int kQuantGroupSizeValue>
__global__ __launch_bounds__(kThreadsPerBlock, 1) void EpDispatchCopyToStagingQuantFusedKernel(
    int rank, int numExpertPerToken, int maxNumInpTokenPerRank, void* inpTokenBuf,
    index_t* tokenIndices, float* weightsBuf, void* shmemStagingTokMemObj) {
  static_assert(kQuantGroupSizeValue == 0 || kQuantGroupSizeValue == kQuantGroupSize,
                "unsupported quantization group size");
  static_assert(kHidden % kQuantGroupSize == 0, "hidden size must be divisible by 128");

  constexpr int kNumElemsPerRead = sizeof(int4) / sizeof(hip_bfloat16);
  constexpr int kNumThreadPerGroup = kQuantGroupSize / kNumElemsPerRead;
  constexpr int kNumScales = kHidden / kQuantGroupSize;
  constexpr int kOutputScaleDim = kQuantGroupSizeValue == 0 ? 1 : kNumScales;
  constexpr size_t kHiddenInBytes = kHidden * sizeof(hip_bfloat16);
  constexpr size_t kHiddenOutBytes = kHidden;
  constexpr int kHiddenInt4Num = kHiddenInBytes / sizeof(int4);

  const size_t indexBytes = static_cast<size_t>(numExpertPerToken) * sizeof(index_t);
  const size_t weightBytes = static_cast<size_t>(numExpertPerToken) * sizeof(float);
  constexpr size_t scaleBytes = kOutputScaleDim * sizeof(float);
  const size_t xferBytes = (kHiddenOutBytes + kQuantDispatchAlignBytes - 1 + indexBytes +
                            weightBytes + scaleBytes + sizeof(index_t)) /
                           kQuantDispatchAlignBytes * kQuantDispatchAlignBytes;

  const int threadId = static_cast<int>(threadIdx.x);
  constexpr int kNumWarps = kThreadsPerBlock / kWarpSize;
  const int laneId = threadId & (kWarpSize - 1);
  const int warpId = threadId / kWarpSize;
  const int tokenId = static_cast<int>(blockIdx.x);

  uint8_t* tokenDest =
      reinterpret_cast<uint8_t*>(shmemStagingTokMemObj) + static_cast<size_t>(tokenId) * xferBytes;
  uint8_t* topkIdsDest = tokenDest + kHiddenOutBytes;
  uint8_t* topkWeightsDest = topkIdsDest + indexBytes;
  float* scaleDest = reinterpret_cast<float*>(topkWeightsDest + weightBytes);
  uint8_t* sourceTokenDest = topkWeightsDest + weightBytes + scaleBytes;

  const uint8_t* tokenSource =
      reinterpret_cast<const uint8_t*>(inpTokenBuf) + static_cast<size_t>(tokenId) * kHiddenInBytes;
  const index_t* topkIdsSource = tokenIndices + static_cast<size_t>(tokenId) * numExpertPerToken;
  const float* topkWeightsSource = weightsBuf + static_cast<size_t>(tokenId) * numExpertPerToken;

  __shared__ float amaxPerGroup[kNumScales];

  if constexpr (kQuantGroupSizeValue == 0) {
    float localAmax = 0.0f;
    for (int i = threadId; i < kHiddenInt4Num; i += kThreadsPerBlock) {
      const int4 input = __ldg(reinterpret_cast<const int4*>(tokenSource) + i);
      const auto* values = reinterpret_cast<const hip_bfloat16*>(&input);
#pragma unroll
      for (int j = 0; j < kNumElemsPerRead; ++j) {
        localAmax = fmaxf(localAmax, fabsf(static_cast<float>(values[j])));
      }
    }
    localAmax = WarpReduceMax<kWarpSize>(localAmax);
    if (laneId == 0) amaxPerGroup[warpId] = localAmax;
    __syncthreads();
  } else {
    if (threadId < kNumScales) amaxPerGroup[threadId] = 0.0f;
    __syncthreads();
    for (int i = threadId; i < kHiddenInt4Num; i += kThreadsPerBlock) {
      const int4 input = __ldg(reinterpret_cast<const int4*>(tokenSource) + i);
      const auto* values = reinterpret_cast<const hip_bfloat16*>(&input);
      float localAmax = 0.0f;
#pragma unroll
      for (int j = 0; j < kNumElemsPerRead; ++j) {
        localAmax = fmaxf(localAmax, fabsf(static_cast<float>(values[j])));
      }
      localAmax = WarpReduceMax<kNumThreadPerGroup>(localAmax);
      const int scaleOffset = i * kNumElemsPerRead / kQuantGroupSize;
      if ((laneId % kNumThreadPerGroup) == 0) {
        amaxPerGroup[scaleOffset] = localAmax;
      }
    }
    __syncthreads();
  }

  float tokenScale = 0.0f;
  if constexpr (kQuantGroupSizeValue == 0) {
    if (warpId == 0) {
      float tokenAmax = 0.0f;
      if (laneId < kNumWarps) tokenAmax = amaxPerGroup[laneId];
      tokenAmax = WarpReduceMax<kNumWarps>(tokenAmax);
      if (laneId == 0) {
        float tokenScaleInv = 0.0f;
        CalculateScale<kQuantType>(tokenAmax, tokenScale, tokenScaleInv);
        amaxPerGroup[0] = tokenScale;
        scaleDest[0] = tokenScaleInv;
      }
    }
    __syncthreads();
    tokenScale = amaxPerGroup[0];
  }

  for (int i = threadId; i < kHiddenInt4Num; i += kThreadsPerBlock) {
    const int4 input = __ldg(reinterpret_cast<const int4*>(tokenSource) + i);
    const auto* values = reinterpret_cast<const hip_bfloat16*>(&input);
    int2 output;
    if constexpr (kQuantGroupSizeValue == 0) {
      PackQuantizedValues<kQuantType>(values, tokenScale, output);
    } else {
      const int scaleOffset = i * kNumElemsPerRead / kQuantGroupSize;
      float scale = 0.0f;
      float scaleInv = 0.0f;
      CalculateScale<kQuantType>(amaxPerGroup[scaleOffset], scale, scaleInv);
      PackQuantizedValues<kQuantType>(values, scale, output);
      if ((laneId % kNumThreadPerGroup) == 0) {
        scaleDest[scaleOffset] = scaleInv;
      }
    }
    reinterpret_cast<int2*>(tokenDest)[i] = output;
  }

  const int idsWarp = kNumWarps - 2;
  const int weightsWarp = kNumWarps - 1;
  if (warpId == idsWarp && laneId < numExpertPerToken) {
    reinterpret_cast<index_t*>(topkIdsDest)[laneId] = __ldg(topkIdsSource + laneId);
  }
  if (warpId == weightsWarp && laneId < numExpertPerToken) {
    reinterpret_cast<float*>(topkWeightsDest)[laneId] = __ldg(topkWeightsSource + laneId);
  }
  if (warpId == weightsWarp && laneId == 0) {
    *reinterpret_cast<index_t*>(sourceTokenDest) = tokenId + rank * maxNumInpTokenPerRank;
  }
}

template <int kHidden, int kThreadsPerBlock, int kQuantType, int kQuantGroupSizeValue>
void LaunchFusedKernel(int rank, int numExpertPerToken, int maxNumInpTokenPerRank,
                       int curRankNumToken, void* inpTokenBuf, index_t* tokenIndices,
                       float* weightsBuf, void* shmemStagingTokMemObj, hipStream_t stream) {
  hipLaunchKernelGGL((EpDispatchCopyToStagingQuantFusedKernel<kHidden, kThreadsPerBlock, kQuantType,
                                                              kQuantGroupSizeValue>),
                     dim3(curRankNumToken), dim3(kThreadsPerBlock), 0, stream, rank,
                     numExpertPerToken, maxNumInpTokenPerRank, inpTokenBuf, tokenIndices,
                     weightsBuf, shmemStagingTokMemObj);
  const hipError_t error = hipGetLastError();
  if (error != hipSuccess) {
    throw std::runtime_error(std::string("EpDispatchCopyToStagingQuantFused launch failed: ") +
                             hipGetErrorString(error));
  }
}

using FusedLaunchFunc = void (*)(int, int, int, int, void*, index_t*, float*, void*, hipStream_t);

void LaunchEpDispatchCopyToStagingQuantFused(int hiddenDim, int quantType, int quantGroupSize,
                                             int rank, int numExpertPerToken,
                                             int maxNumInpTokenPerRank, int curRankNumToken,
                                             void* inpTokenBuf, index_t* tokenIndices,
                                             float* weightsBuf, int scaleDim, int scaleTypeSize,
                                             int tokenBytes, void* shmemStagingTokMemObj,
                                             int threadsPerBlock, hipStream_t stream) {
  if (curRankNumToken <= 0 || curRankNumToken > maxNumInpTokenPerRank) {
    throw std::invalid_argument("invalid curRankNumToken");
  }
  if (numExpertPerToken <= 0 || numExpertPerToken >= 64) {
    throw std::invalid_argument("numExpertPerToken must be in (0, 64)");
  }
  if (scaleTypeSize != static_cast<int>(sizeof(float)) ||
      tokenBytes != static_cast<int>(sizeof(hip_bfloat16))) {
    throw std::invalid_argument("fused quant kernel expects BF16 input and FP32 scales");
  }
  if (quantGroupSize != 0 && quantGroupSize != kQuantGroupSize) {
    throw std::invalid_argument("quantGroupSize must be 0 or 128");
  }
  const int expectedScaleDim = quantGroupSize == 0 ? 1 : hiddenDim / kQuantGroupSize;
  if (scaleDim != expectedScaleDim || hiddenDim % kQuantGroupSize != 0) {
    throw std::invalid_argument("scaleDim does not match quantGroupSize");
  }
  if (threadsPerBlock != 512 && threadsPerBlock != 1024) {
    throw std::invalid_argument("fused quant kernel supports only 512- and 1024-thread launches");
  }

#define MORI_SELECT_FUSED(HIDDEN, QTYPE, GROUP)                     \
  do {                                                              \
    if (threadsPerBlock == 512)                                     \
      dispatchFunc = LaunchFusedKernel<HIDDEN, 512, QTYPE, GROUP>;  \
    else                                                            \
      dispatchFunc = LaunchFusedKernel<HIDDEN, 1024, QTYPE, GROUP>; \
  } while (false)

#define MORI_DISPATCH_HIDDEN(HIDDEN)                                                           \
  do {                                                                                         \
    FusedLaunchFunc dispatchFunc = nullptr;                                                    \
    if (quantGroupSize == 0) {                                                                 \
      switch (quantType) {                                                                     \
        case kQuantInt8:                                                                       \
          MORI_SELECT_FUSED(HIDDEN, kQuantInt8, 0);                                            \
          break;                                                                               \
        case kQuantFp8E4M3:                                                                    \
          MORI_SELECT_FUSED(HIDDEN, kQuantFp8E4M3, 0);                                         \
          break;                                                                               \
        case kQuantFp8Ue8M0:                                                                   \
          MORI_SELECT_FUSED(HIDDEN, kQuantFp8Ue8M0, 0);                                        \
          break;                                                                               \
        case kQuantFp8E5M2:                                                                    \
          MORI_SELECT_FUSED(HIDDEN, kQuantFp8E5M2, 0);                                         \
          break;                                                                               \
        default:                                                                               \
          throw std::invalid_argument("unsupported dispatch quant type");                      \
      }                                                                                        \
    } else {                                                                                   \
      switch (quantType) {                                                                     \
        case kQuantInt8:                                                                       \
          MORI_SELECT_FUSED(HIDDEN, kQuantInt8, kQuantGroupSize);                              \
          break;                                                                               \
        case kQuantFp8E4M3:                                                                    \
          MORI_SELECT_FUSED(HIDDEN, kQuantFp8E4M3, kQuantGroupSize);                           \
          break;                                                                               \
        case kQuantFp8Ue8M0:                                                                   \
          MORI_SELECT_FUSED(HIDDEN, kQuantFp8Ue8M0, kQuantGroupSize);                          \
          break;                                                                               \
        case kQuantFp8E5M2:                                                                    \
          MORI_SELECT_FUSED(HIDDEN, kQuantFp8E5M2, kQuantGroupSize);                           \
          break;                                                                               \
        default:                                                                               \
          throw std::invalid_argument("unsupported dispatch quant type");                      \
      }                                                                                        \
    }                                                                                          \
    dispatchFunc(rank, numExpertPerToken, maxNumInpTokenPerRank, curRankNumToken, inpTokenBuf, \
                 tokenIndices, weightsBuf, shmemStagingTokMemObj, stream);                     \
  } while (false)

  switch (hiddenDim) {
    case 2048:
      MORI_DISPATCH_HIDDEN(2048);
      break;
    case 2560:
      MORI_DISPATCH_HIDDEN(2560);
      break;
    case 3072:
      MORI_DISPATCH_HIDDEN(3072);
      break;
    case 4096:
      MORI_DISPATCH_HIDDEN(4096);
      break;
    case 5120:
      MORI_DISPATCH_HIDDEN(5120);
      break;
    case 6144:
      MORI_DISPATCH_HIDDEN(6144);
      break;
    case 7168:
      MORI_DISPATCH_HIDDEN(7168);
      break;
    case 8192:
      MORI_DISPATCH_HIDDEN(8192);
      break;
    default:
      throw std::invalid_argument("fused quant kernel does not support this hiddenDim");
  }

#undef MORI_DISPATCH_HIDDEN
#undef MORI_SELECT_FUSED
}

//
//
//
//
//
//
//
//
//
//
//

// *****************************************  Dispatch RDMA Send + IPC
// **********************************
constexpr int kRecordAlignment = 16;
constexpr uint64_t kRecvTimeoutCycles = 10000000000ull;

__forceinline__ __host__ __device__ size_t RecordBytes(int hiddenDim, int scaleDim, int topk) {
  const size_t payload = static_cast<size_t>(hiddenDim) +
                         static_cast<size_t>(topk) * sizeof(index_t) +
                         static_cast<size_t>(topk) * sizeof(float) +
                         static_cast<size_t>(scaleDim) * sizeof(float) + sizeof(index_t);
  return (payload + kRecordAlignment - 1) / kRecordAlignment * kRecordAlignment;
}

__forceinline__ __device__ void RouteChunkTokenExpert(
    int rank, int worldSize, int gpuPerNode, int hiddenDim, int scaleDim, int maxNumInpTokenPerRank,
    int numExpertPerRank, int numExpertPerToken, const uint8_t* tokenRecord, int mapIndex,
    int expertSlot, index_t* destinationMap,
    mori::application::SymmMemObjPtr standardPackedRecvXMemObj,
    mori::application::SymmMemObjPtr standardPackedRecvScalesMemObj,
    mori::application::SymmMemObjPtr standardPackedRecvCountMemObj,
    mori::application::SymmMemObjPtr standardPackedRecvSrcInfoMemObj) {
  const int laneId = threadIdx.x & (warpSize - 1);
  const int myNode = rank / gpuPerNode;
  const int64_t maxTokensPerExpert = static_cast<int64_t>(worldSize) * maxNumInpTokenPerRank;
  const uint64_t packedEntriesPerPe = static_cast<uint64_t>(numExpertPerRank) * maxTokensPerExpert;
  const size_t hiddenBytes = static_cast<size_t>(hiddenDim);
  const size_t indexBytes = static_cast<size_t>(numExpertPerToken) * sizeof(index_t);
  const size_t weightBytes = static_cast<size_t>(numExpertPerToken) * sizeof(float);
  const size_t scaleBytes = static_cast<size_t>(scaleDim) * sizeof(float);

  const auto* indices = reinterpret_cast<const index_t*>(tokenRecord + hiddenBytes);
  const index_t destinationExpert = indices[expertSlot];

  if (destinationExpert == index_t{-1}) {
    if (laneId == 0) destinationMap[mapIndex] = index_t{-1};
    return;
  }

  const int destinationPe = static_cast<int>(destinationExpert / numExpertPerRank);
  if (destinationPe / gpuPerNode != myNode) {
    if (laneId == 0) destinationMap[mapIndex] = index_t{-1};
    return;
  }

  const int localExpert =
      static_cast<int>(destinationExpert - static_cast<index_t>(destinationPe) * numExpertPerRank);
  int* packedCount = standardPackedRecvCountMemObj->template GetAs<int*>(destinationPe);
  int* packedSource = standardPackedRecvSrcInfoMemObj->template GetAs<int*>(destinationPe);
  uint8_t* packedX = standardPackedRecvXMemObj->template GetAs<uint8_t*>(destinationPe);
  uint8_t* packedScales = standardPackedRecvScalesMemObj->template GetAs<uint8_t*>(destinationPe);

  uint32_t slot = 0;
  if (laneId == 0) {
    slot = atomicAdd(packedCount + localExpert, 1u);
    const uint64_t linearIndex = static_cast<uint64_t>(localExpert) * maxTokensPerExpert + slot;
    const index_t sourceToken = reinterpret_cast<const index_t*>(
        tokenRecord + hiddenBytes + indexBytes + weightBytes + scaleBytes)[0];
    packedSource[linearIndex] = static_cast<int>(sourceToken);
    destinationMap[mapIndex] = static_cast<index_t>(
        static_cast<uint64_t>(destinationPe) * packedEntriesPerPe + linearIndex);
  }
  slot = __shfl(slot, 0);

  const uint64_t linearIndex = static_cast<uint64_t>(localExpert) * maxTokensPerExpert + slot;
  core::WarpCopy<uint8_t, 7>(packedX + static_cast<size_t>(linearIndex) * hiddenBytes, tokenRecord,
                             hiddenBytes);
  //  Op Scale copy
  auto* dstScales =
      reinterpret_cast<float*>(packedScales + static_cast<size_t>(linearIndex) * scaleBytes);
  const auto* srcScales =
      reinterpret_cast<const float*>(tokenRecord + hiddenBytes + indexBytes + weightBytes);

  for (int i = laneId; i < scaleDim; i += warpSize) {
    dstScales[i] = srcScales[i];
  }
}

__forceinline__ __device__ void DispatchIntraNodeChunk(
    int rank, int worldSize, int gpuPerNode, int hiddenDim, int scaleDim, int maxNumInpTokenPerRank,
    int numExpertPerRank, int numExpertPerToken, int rdmaBlockNum, int curRankNumToken,

    mori::application::SymmMemObjPtr shmemStagingTokMemObj,
    index_t* dispDestTokIdMap,  //
    mori::application::SymmMemObjPtr standardPackedRecvXMemObj,
    mori::application::SymmMemObjPtr standardPackedRecvScalesMemObj,
    mori::application::SymmMemObjPtr standardPackedRecvCountMemObj,
    mori::application::SymmMemObjPtr standardPackedRecvSrcInfoMemObj) {
  const int warpId = threadIdx.x / warpSize;
  const int warpNum = blockDim.x / warpSize;
  const int localBlockId = static_cast<int>(blockIdx.x) - rdmaBlockNum;
  const int localBlockNum = static_cast<int>(gridDim.x) - rdmaBlockNum;

  const int tokensPerBlock = (curRankNumToken + localBlockNum - 1) / localBlockNum;
  const int firstToken = localBlockId * tokensPerBlock;
  const int lastToken = min(firstToken + tokensPerBlock, curRankNumToken);
  const size_t recordBytes = RecordBytes(hiddenDim, scaleDim, numExpertPerToken);
  const uint8_t* staging = shmemStagingTokMemObj->template GetAs<const uint8_t*>();

  for (int task = warpId; task < (lastToken - firstToken) * numExpertPerToken; task += warpNum) {
    const int tokenId = firstToken + task / numExpertPerToken;
    const int expertSlot = task % numExpertPerToken;
    RouteChunkTokenExpert(
        rank, worldSize, gpuPerNode, hiddenDim, scaleDim, maxNumInpTokenPerRank, numExpertPerRank,
        numExpertPerToken,
        staging + static_cast<size_t>(tokenId) * recordBytes,  // Token meg start ptr
        tokenId * numExpertPerToken + expertSlot,              // dispDestTokIdMap write Idx
        expertSlot,                                            // experts slot in topk
        dispDestTokIdMap, standardPackedRecvXMemObj, standardPackedRecvScalesMemObj,
        standardPackedRecvCountMemObj, standardPackedRecvSrcInfoMemObj);
  }
}

__forceinline__ __device__ void DispatchInterNodeChunkSend(
    int rank, int worldSize, int gpuPerNode, int hiddenDim, int scaleDim, int maxNumInpTokenPerRank,
    int numExpertPerToken, int rdmaBlockNum, int curRankNumToken,

    mori::application::SymmMemObjPtr shmemStagingTokMemObj,
    mori::application::SymmMemObjPtr shmemDispatchInpTokMemObj,
    mori::application::SymmMemObjPtr interNodeChunkFlagMemObj) {
  const int myNode = rank / gpuPerNode;
  const int nodeCount = worldSize / gpuPerNode;
  const size_t recordBytes = RecordBytes(hiddenDim, scaleDim, numExpertPerToken);

  for (int node = static_cast<int>(blockIdx.x); node < nodeCount; node += rdmaBlockNum) {
    if (node == myNode) continue;
    const size_t dataOffset = static_cast<size_t>(myNode) * maxNumInpTokenPerRank * recordBytes;
    const size_t signalOffset = static_cast<size_t>(myNode) * sizeof(uint64_t);
    const int proxyPe = node * gpuPerNode + (rank % gpuPerNode);
    //
    if (threadIdx.x == 0) {
      shmem::ShmemPutMemNbiSignalThreadOp(shmemDispatchInpTokMemObj, dataOffset,
                                          shmemStagingTokMemObj, 0, curRankNumToken * recordBytes,
                                          interNodeChunkFlagMemObj, signalOffset,
                                          static_cast<uint64_t>(curRankNumToken) + 1, proxyPe, 0);
    }
  }
}

__launch_bounds__(512, 1) __global__ void EpDispatchInterNodeFusedQuantChunkHcu(
    int rank, int worldSize, int gpuPerNode, int hiddenDim, int scaleDim, int maxNumInpTokenPerRank,
    int numExpertPerRank, int numExpertPerToken, int rdmaBlockNum, int curRankNumToken,

    mori::application::SymmMemObjPtr shmemStagingTokMemObj,
    mori::application::SymmMemObjPtr shmemDispatchInpTokMemObj,
    mori::application::SymmMemObjPtr interNodeChunkFlagMemObj,

    index_t* dispDestTokIdMap, mori::application::SymmMemObjPtr standardPackedRecvXMemObj,
    mori::application::SymmMemObjPtr standardPackedRecvScalesMemObj,
    mori::application::SymmMemObjPtr standardPackedRecvCountMemObj,
    mori::application::SymmMemObjPtr standardPackedRecvSrcInfoMemObj) {
  if (blockIdx.x < rdmaBlockNum) {
    DispatchInterNodeChunkSend(
        rank, worldSize, gpuPerNode, hiddenDim, scaleDim, maxNumInpTokenPerRank, numExpertPerToken,
        rdmaBlockNum, curRankNumToken,

        shmemStagingTokMemObj, shmemDispatchInpTokMemObj, interNodeChunkFlagMemObj);
  } else {
    DispatchIntraNodeChunk(rank, worldSize, gpuPerNode, hiddenDim, scaleDim, maxNumInpTokenPerRank,
                           numExpertPerRank, numExpertPerToken, rdmaBlockNum, curRankNumToken,

                           shmemStagingTokMemObj, dispDestTokIdMap, standardPackedRecvXMemObj,
                           standardPackedRecvScalesMemObj, standardPackedRecvCountMemObj,
                           standardPackedRecvSrcInfoMemObj);
  }
}

__launch_bounds__(512, 1) __global__
    void EpDispatchRdmaRecvHCU(int rank, int worldSize, int gpuPerNode, int hiddenDim, int scaleDim,
                               int maxNumInpTokenPerRank, int numExpertPerRank,
                               int numExpertPerToken, int rdmaBlockNum, int curRankNumToken,

                               mori::application::SymmMemObjPtr shmemDispatchInpTokMemObj,
                               mori::application::SymmMemObjPtr interNodeChunkFlagMemObj,

                               index_t* interNodeDispDestTokIdMap,
                               mori::application::SymmMemObjPtr standardPackedRecvXMemObj,
                               mori::application::SymmMemObjPtr standardPackedRecvScalesMemObj,
                               mori::application::SymmMemObjPtr standardPackedRecvCountMemObj,
                               mori::application::SymmMemObjPtr standardPackedRecvSrcInfoMemObj) {
  const int laneId = threadIdx.x & (warpSize - 1);
  const int warpId = threadIdx.x / warpSize;
  const int warpNum = blockDim.x / warpSize;
  const int globalWarpId = static_cast<int>(blockIdx.x) * warpNum + warpId;
  const int globalWarpNum = static_cast<int>(gridDim.x) * warpNum;
  const int myNode = rank / gpuPerNode;
  const int nodeCount = worldSize / gpuPerNode;

  const size_t recordBytes = RecordBytes(hiddenDim, scaleDim, numExpertPerToken);
  uint64_t* flags = interNodeChunkFlagMemObj->template GetAs<uint64_t*>();
  const uint8_t* received = shmemDispatchInpTokMemObj->template GetAs<const uint8_t*>();

  for (int node = 0; node < nodeCount; node++) {
    if (node == myNode) continue;

    uint64_t signal = 0;
    if (laneId == 0) {
      const uint64_t begin = wall_clock64();
      while ((signal = core::AtomicLoadRelaxedSystem(flags + node)) == 0) {
        if (wall_clock64() - begin > kRecvTimeoutCycles) {
          printf(
              "Mori Error: "
              "timeout=DispatchRdmaRecv rank=%d source_node=%d flag_addr=%p current=%llu\\n",
              rank, node, flags + node, static_cast<unsigned long long>(signal));
          __builtin_trap();
        }
      }
    }
    signal = __shfl(signal, 0);
    const int curTokenCount = signal - 1;

    for (int task = globalWarpId; task < curTokenCount * numExpertPerToken; task += globalWarpNum) {
      const int tokenId = task / numExpertPerToken;
      const int expertSlot = task % numExpertPerToken;
      const int globalTokenId = node * maxNumInpTokenPerRank + tokenId;
      RouteChunkTokenExpert(
          rank, worldSize, gpuPerNode, hiddenDim, scaleDim, maxNumInpTokenPerRank, numExpertPerRank,
          numExpertPerToken, received + static_cast<size_t>(globalTokenId) * recordBytes,
          globalTokenId * numExpertPerToken + expertSlot, expertSlot, interNodeDispDestTokIdMap,
          standardPackedRecvXMemObj, standardPackedRecvScalesMemObj, standardPackedRecvCountMemObj,
          standardPackedRecvSrcInfoMemObj);
    }
  }
}

__forceinline__ __device__ void DispatchIPC(
    int rank, int worldSize, int gpuPerNode, int hiddenDim, int scaleDim, int maxNumInpTokenPerRank,
    int numExpertPerRank, int numExpertPerToken, int rdmaBlockNum, int curRankNumToken,

    mori::application::SymmMemObjPtr shmemStagingTokMemObj,
    index_t* dispDestTokIdMap,  //
    mori::application::SymmMemObjPtr standardPackedRecvXMemObj,
    mori::application::SymmMemObjPtr standardPackedRecvScalesMemObj,
    mori::application::SymmMemObjPtr standardPackedRecvCountMemObj,
    mori::application::SymmMemObjPtr standardPackedRecvSrcInfoMemObj) {
  const int warpId = threadIdx.x / warpSize;
  const int warpNum = blockDim.x / warpSize;
  const int localBlockId = static_cast<int>(blockIdx.x) - rdmaBlockNum;
  const int localBlockNum = static_cast<int>(gridDim.x) - rdmaBlockNum;

  const int tokensPerBlock = (curRankNumToken + localBlockNum - 1) / localBlockNum;
  const int firstToken = localBlockId * tokensPerBlock;
  const int lastToken = min(firstToken + tokensPerBlock, curRankNumToken);
  const size_t recordBytes = RecordBytes(hiddenDim, scaleDim, numExpertPerToken);
  const uint8_t* staging = shmemStagingTokMemObj->template GetAs<const uint8_t*>();

  for (int task = warpId; task < (lastToken - firstToken) * numExpertPerToken; task += warpNum) {
    const int tokenId = firstToken + task / numExpertPerToken;
    const int expertSlot = task % numExpertPerToken;
    RouteChunkTokenExpert(
        rank, worldSize, gpuPerNode, hiddenDim, scaleDim, maxNumInpTokenPerRank, numExpertPerRank,
        numExpertPerToken,
        staging + static_cast<size_t>(tokenId) * recordBytes,  // Token meg start ptr
        tokenId * numExpertPerToken + expertSlot,              // dispDestTokIdMap write Idx
        expertSlot,                                            // experts slot in topk
        dispDestTokIdMap, standardPackedRecvXMemObj, standardPackedRecvScalesMemObj,
        standardPackedRecvCountMemObj, standardPackedRecvSrcInfoMemObj);
  }
}

__forceinline__ __device__ void DispatchRdma(
    int rank, int worldSize, int gpuPerNode, int hiddenDim, int scaleDim, int maxNumInpTokenPerRank,
    int numExpertPerRank, int numExpertPerToken, int rdmaBlockNum, int curRankNumToken,

    mori::application::SymmMemObjPtr shmemStagingTokMemObj,
    mori::application::SymmMemObjPtr shmemDispatchInpTokMemObj,
    mori::application::SymmMemObjPtr interNodeChunkFlagMemObj,

    index_t* interNodeDispDestTokIdMap, mori::application::SymmMemObjPtr standardPackedRecvXMemObj,
    mori::application::SymmMemObjPtr standardPackedRecvScalesMemObj,
    mori::application::SymmMemObjPtr standardPackedRecvCountMemObj,
    mori::application::SymmMemObjPtr standardPackedRecvSrcInfoMemObj) {
  const int laneId = threadIdx.x & (warpSize - 1);
  const int warpId = threadIdx.x / warpSize;
  const int warpNum = blockDim.x / warpSize;
  const int globalWarpId = static_cast<int>(blockIdx.x) * warpNum + warpId;
  const int globalWarpNum = rdmaBlockNum * warpNum;
  const int myNode = rank / gpuPerNode;
  const int nodeCount = worldSize / gpuPerNode;

  const size_t recordBytes = RecordBytes(hiddenDim, scaleDim, numExpertPerToken);
  uint64_t* flags = interNodeChunkFlagMemObj->template GetAs<uint64_t*>();
  const uint8_t* received = shmemDispatchInpTokMemObj->template GetAs<const uint8_t*>();

  // RDMA Send
  for (int node = static_cast<int>(blockIdx.x); node < nodeCount; node += rdmaBlockNum) {
    if (node == myNode) continue;
    const size_t dataOffset = static_cast<size_t>(myNode) * maxNumInpTokenPerRank * recordBytes;
    const size_t signalOffset = static_cast<size_t>(myNode) * sizeof(uint64_t);
    const int proxyPe = node * gpuPerNode + (rank % gpuPerNode);
    //
    if (threadIdx.x == 0) {
      shmem::ShmemPutMemNbiSignalThreadOp(shmemDispatchInpTokMemObj, dataOffset,
                                          shmemStagingTokMemObj, 0, curRankNumToken * recordBytes,
                                          interNodeChunkFlagMemObj, signalOffset,
                                          static_cast<uint64_t>(curRankNumToken) + 1, proxyPe, 0);
    }
  }

  for (int node = 0; node < nodeCount; node++) {
    if (node == myNode) continue;
    uint64_t signal = 0;
    if (laneId == 0) {
      const uint64_t begin = wall_clock64();
      while ((signal = core::AtomicLoadRelaxedSystem(flags + node)) == 0) {
        __builtin_amdgcn_s_sleep(NUM_WAIT_CYCLES_TIMES_64);
        if (wall_clock64() - begin > kRecvTimeoutCycles) {
          __builtin_trap();
        }
      }
    }
    signal = __shfl(signal, 0);
    const int curTokenCount = signal - 1;

    for (int task = globalWarpId; task < curTokenCount * numExpertPerToken; task += globalWarpNum) {
      const int tokenId = task / numExpertPerToken;
      const int expertSlot = task % numExpertPerToken;
      const int globalTokenId = node * maxNumInpTokenPerRank + tokenId;
      RouteChunkTokenExpert(
          rank, worldSize, gpuPerNode, hiddenDim, scaleDim, maxNumInpTokenPerRank, numExpertPerRank,
          numExpertPerToken, received + static_cast<size_t>(globalTokenId) * recordBytes,
          globalTokenId * numExpertPerToken + expertSlot, expertSlot, interNodeDispDestTokIdMap,
          standardPackedRecvXMemObj, standardPackedRecvScalesMemObj, standardPackedRecvCountMemObj,
          standardPackedRecvSrcInfoMemObj);
    }
  }
}

__launch_bounds__(512, 1) __global__
    void DispatchIpcRdma(int rank, int worldSize, int gpuPerNode, int hiddenDim, int scaleDim,
                         int maxNumInpTokenPerRank, int numExpertPerRank, int numExpertPerToken,
                         int rdmaBlockNum, int curRankNumToken,

                         mori::application::SymmMemObjPtr shmemStagingTokMemObj,

                         index_t* dispDestTokIdMap,           //
                         index_t* interNodeDispDestTokIdMap,  //

                         mori::application::SymmMemObjPtr interNodeChunkFlagMemObj,
                         mori::application::SymmMemObjPtr shmemDispatchInpTokMemObj,

                         mori::application::SymmMemObjPtr standardPackedRecvXMemObj,
                         mori::application::SymmMemObjPtr standardPackedRecvScalesMemObj,
                         mori::application::SymmMemObjPtr standardPackedRecvCountMemObj,
                         mori::application::SymmMemObjPtr standardPackedRecvSrcInfoMemObj) {
  if (blockIdx.x < rdmaBlockNum) {
    DispatchRdma(rank, worldSize, gpuPerNode, hiddenDim, scaleDim, maxNumInpTokenPerRank,
                 numExpertPerRank, numExpertPerToken, rdmaBlockNum, curRankNumToken,

                 shmemStagingTokMemObj, shmemDispatchInpTokMemObj, interNodeChunkFlagMemObj,

                 interNodeDispDestTokIdMap, standardPackedRecvXMemObj,
                 standardPackedRecvScalesMemObj, standardPackedRecvCountMemObj,
                 standardPackedRecvSrcInfoMemObj);
  } else {
    DispatchIPC(rank, worldSize, gpuPerNode, hiddenDim, scaleDim, maxNumInpTokenPerRank,
                numExpertPerRank, numExpertPerToken, rdmaBlockNum, curRankNumToken,

                shmemStagingTokMemObj,
                dispDestTokIdMap,  //
                standardPackedRecvXMemObj, standardPackedRecvScalesMemObj,
                standardPackedRecvCountMemObj, standardPackedRecvSrcInfoMemObj);
  }
}

__global__ void DispatchSync_v0(int rank, int worldSize, int gpuPerNode, int numExpertPerRank,
                                int maxNumInpTokenPerRank,

                                mori::application::SymmMemObjPtr interNodeChunkFlagMemObj,
                                mori::application::SymmMemObjPtr dispatchSyncMemObj,
                                uint64_t* crossDeviceBarrierFlag) {
  const int thdId = threadIdx.x;
  const int laneId = threadIdx.x & (warpSize - 1);
  const int warpNum = blockDim.x / warpSize;
  const int globalWarpNum = gridDim.x * warpNum;
  const int myPe = rank;
  const int myNode = myPe / gpuPerNode;
  const int nodeCount = worldSize / gpuPerNode;
  const int warpId = thdId / warpSize;
  const int globalWarpId = blockIdx.x * warpNum + warpId;
  const int nNodes = worldSize / gpuPerNode;
  const int nodePeOffset = myNode * gpuPerNode;

  if (laneId < gpuPerNode) {
    const int destPe = myNode * gpuPerNode + laneId;
    int* signal = dispatchSyncMemObj->template GetAs<int*>(destPe) + myPe;
    core::AtomicStoreSeqCstSystem(signal, 1);
  }

  int* dispatchBarrierPerNodePtr = dispatchSyncMemObj->template GetAs<int*>();
  for (int destPe = nodePeOffset + laneId; destPe < (nodePeOffset + gpuPerNode);
       destPe += warpSize) {
    int* signal = dispatchBarrierPerNodePtr + destPe;
    const uint64_t begin = wall_clock64();
    int observed = 0;
    while ((observed = core::AtomicLoadRelaxedSystem(signal)) <= 0) {
      if (wall_clock64() - begin > kRecvTimeoutCycles) {
        printf(
            "Mori Error: timeout=DispatchSyncLocal rank=%d node=%d peer=%d "
            "observed=%d addr=%p\\n",
            rank, myNode, destPe, observed, signal);
        __builtin_trap();
      }
    }
    core::AtomicStoreSeqCstSystem(signal, 0);
  }

  if (laneId == 0) {
    atomicAdd(crossDeviceBarrierFlag, 1);
  }
}

//

__launch_bounds__(512, 1) __global__
    void CombineSync_v0(int rank, int gpuPerNode, int numExpertPerRank,

                        uint64_t* crossDeviceBarrierFlag,
                        mori::application::SymmMemObjPtr crossDeviceBarrierMemObj,
                        mori::application::SymmMemObjPtr standardPackedRecvCountMemObj) {
  const int laneId = threadIdx.x & (warpSize - 1);
  const int myNode = rank / gpuPerNode;

  int* packedRecvCount = standardPackedRecvCountMemObj->template GetAs<int*>();
  for (int e = threadIdx.x; e < numExpertPerRank; e += blockDim.x) {
    packedRecvCount[e] = 0;
  }

  uint64_t barrierFlag = 0;
  if (laneId == 0) {
    barrierFlag = core::AtomicLoadRelaxed(crossDeviceBarrierFlag);
  }
  barrierFlag = __shfl(barrierFlag, 0);

  uint64_t* localBarrierPtr = crossDeviceBarrierMemObj->template GetAs<uint64_t*>();
  if (laneId < gpuPerNode) {
    const int destPe = myNode * gpuPerNode + laneId;
    core::AtomicStoreRelaxedSystem(
        crossDeviceBarrierMemObj->template GetAs<uint64_t*>(destPe) + rank, barrierFlag);
    const uint64_t begin = wall_clock64();
    uint64_t observed = 0;
    while ((observed = core::AtomicLoadRelaxedSystem(localBarrierPtr + destPe)) != barrierFlag) {
      if (wall_clock64() - begin > kRecvTimeoutCycles) {
        printf(
            "Mori Error: timeout=CombineSyncLocal rank=%d node=%d peer=%d "
            "epoch=%llu observed=%llu addr=%p\\n",
            rank, myNode, destPe, static_cast<unsigned long long>(barrierFlag),
            static_cast<unsigned long long>(observed), localBarrierPtr + destPe);
        __builtin_trap();
      }
    }
  }
}

__forceinline__ __device__ void CombineIntraNodeFusedQuantChunkHcu(
    int rank, int worldSize, int gpuPerNode, int hiddenDim, int maxNumInpTokenPerRank,
    int numExpertPerRank, int numExpertPerToken, int rdmaBlockNum, int curRankNumToken,

    index_t* dispDestTokIdMap, const float* topkWeights,

    mori::application::SymmMemObjPtr standardCombineInputXMemObj,
    mori::application::SymmMemObjPtr shmemCombineInpTokMemObj) {
  const int thdId = threadIdx.x;
  const int laneId = threadIdx.x & (warpSize - 1);
  const int warpId = thdId / warpSize;
  const int warpNum = blockDim.x / warpSize;
  const int blockNum = gridDim.x;
  const int globalWarpId = blockIdx.x * warpNum + warpId;
  const int myNode = rank / gpuPerNode;
  const int nNodes = worldSize / gpuPerNode;
  const int maxNumTokensToRecvPerRank = maxNumInpTokenPerRank;
  const int64_t maxTokensPerExpert = static_cast<int64_t>(worldSize) * maxNumInpTokenPerRank;
  const uint64_t packedEntriesPerPe = static_cast<uint64_t>(numExpertPerRank) * maxTokensPerExpert;
  const size_t hiddenBytes = static_cast<size_t>(hiddenDim) * sizeof(hip_bfloat16);

  const int blockOffset = rdmaBlockNum;
  const int xgmiBlockNum = blockNum - blockOffset;
  const int xgmiWarpNum = xgmiBlockNum * warpNum;

  extern __shared__ char sharedMem[];
  auto** allSrcPtrs = reinterpret_cast<hip_bfloat16**>(sharedMem);
  auto* allSrcScales = reinterpret_cast<float*>(allSrcPtrs + warpNum * numExpertPerToken);

  auto** srcPtrs = allSrcPtrs + warpId * numExpertPerToken;
  auto* srcScales = allSrcScales + warpId * numExpertPerToken;

  uint8_t* stagingPtr =
      shmemCombineInpTokMemObj->template GetAs<uint8_t*>() +
      static_cast<size_t>(nNodes + myNode) * maxNumTokensToRecvPerRank * hiddenBytes;
  constexpr int kWarpsPerToken = 4;
  const int hiddenDimPerWarp = (hiddenDim + kWarpsPerToken - 1) / kWarpsPerToken;
  for (int i = globalWarpId - blockOffset * warpNum; i < (curRankNumToken * kWarpsPerToken);
       i += xgmiWarpNum) {
    const int tokenId = i / kWarpsPerToken;
    const int inTokenPartId = i % kWarpsPerToken;
    const int hiddenDimOffset = inTokenPartId * hiddenDimPerWarp;
    const int remainingHiddenDim = hiddenDim - hiddenDimOffset;
    const int hiddenDimSize =
        remainingHiddenDim <= 0
            ? 0
            : (remainingHiddenDim < hiddenDimPerWarp ? remainingHiddenDim : hiddenDimPerWarp);

    if (laneId < numExpertPerToken) {
      srcPtrs[laneId] = nullptr;
      srcScales[laneId] = 0.0f;

      const index_t encodedDirectSlot = dispDestTokIdMap[tokenId * numExpertPerToken + laneId];
      if (encodedDirectSlot >= 0) {
        const uint64_t encodedSlot = static_cast<uint64_t>(encodedDirectSlot);
        const int destPe = static_cast<int>(encodedSlot / packedEntriesPerPe);
        const uint64_t packedLinearIndex =
            encodedSlot - static_cast<uint64_t>(destPe) * packedEntriesPerPe;

        srcPtrs[laneId] = standardCombineInputXMemObj->template GetAs<hip_bfloat16*>(destPe) +
                          static_cast<size_t>(packedLinearIndex) * hiddenDim + hiddenDimOffset;
        srcScales[laneId] = topkWeights[tokenId * numExpertPerToken + laneId];
      }
    }

    __syncwarp();

    core::WarpAccum<hip_bfloat16, 4>(
        reinterpret_cast<hip_bfloat16*>(stagingPtr + static_cast<size_t>(tokenId) * hiddenBytes) +
            hiddenDimOffset,
        srcPtrs, srcScales, numExpertPerToken, hiddenDimSize);
  }
}

__forceinline__ __device__ void CombineInterNodeFusedQuantChunkHcu(
    int rank, int worldSize, int gpuPerNode, int hiddenDim, int scaleDim, int maxNumInpTokenPerRank,
    int numExpertPerRank, int numExpertPerToken, int rdmaBlockNum,

    uint64_t* interNodeChunkFlagMemObjPtr,

    const uint8_t* shmemDispatchInpTokMemObjPtr,
    mori::application::SymmMemObjPtr standardCombineInputXMemObj,
    index_t* interNodeDispDestTokIdMap, mori::application::SymmMemObjPtr shmemCombineInpTokMemObj,

    index_t* interNodeChunkFlagCombine,

    uint64_t* crossDeviceBarrierFlag, mori::application::SymmMemObjPtr crossDeviceBarrierMemObj) {
  const int laneId = threadIdx.x & (warpSize - 1);
  const int warpId = threadIdx.x / warpSize;
  const int warpNum = blockDim.x / warpSize;
  const int blockNum = gridDim.x;

  const int myNode = rank / gpuPerNode;
  const int nNodes = worldSize / gpuPerNode;
  const int maxNumTokensToRecvPerRank = maxNumInpTokenPerRank;
  const int64_t maxTokensPerExpert = static_cast<int64_t>(worldSize) * maxNumInpTokenPerRank;
  const uint64_t packedEntriesPerPe = static_cast<uint64_t>(numExpertPerRank) * maxTokensPerExpert;

  const size_t hiddenBytes = static_cast<size_t>(hiddenDim) * sizeof(hip_bfloat16);
  const size_t indexBytes = static_cast<size_t>(numExpertPerToken) * sizeof(index_t);
  const size_t weightBytes = static_cast<size_t>(numExpertPerToken) * sizeof(float);

  const size_t dispatchHiddenBytes = static_cast<size_t>(hiddenDim) * sizeof(uint8_t);
  const size_t dispatchScaleBytes = static_cast<size_t>(scaleDim) * sizeof(float);
  const size_t dispatchPayloadBytes =
      dispatchHiddenBytes + indexBytes + weightBytes + dispatchScaleBytes + sizeof(index_t);
  const size_t dispatchXferBytes = (dispatchPayloadBytes + 15) / 16 * 16;

  uint8_t* rdmaBufferPtr = shmemCombineInpTokMemObj->template GetAs<uint8_t*>();
  extern __shared__ char sharedMem[];
  auto** allSrcPtrs = reinterpret_cast<hip_bfloat16**>(sharedMem);
  auto* allSrcScales = reinterpret_cast<float*>(allSrcPtrs + warpNum * numExpertPerToken);
  auto** srcPtrs = allSrcPtrs + warpId * numExpertPerToken;
  auto* srcScales = allSrcScales + warpId * numExpertPerToken;
  constexpr int warpsPerToken = 4;
  const int tokenGroupsPerBlock = warpNum / warpsPerToken;
  const int hiddenDimPerWarp = (hiddenDim + warpsPerToken - 1) / warpsPerToken;  //

  //
  for (int node_idx = 0; node_idx < nNodes; node_idx++) {
    if (node_idx == myNode) continue;

    uint64_t thisNodeTokenNum =
        core::AtomicLoadRelaxedSystem(interNodeChunkFlagMemObjPtr + node_idx);
    thisNodeTokenNum -= 1;

    //
    const int tokenGroup = warpId / warpsPerToken;
    const int inTokenPartId = warpId % warpsPerToken;
    for (int tokenId = blockIdx.x * tokenGroupsPerBlock + tokenGroup; tokenId < thisNodeTokenNum;
         tokenId += tokenGroupsPerBlock * rdmaBlockNum) {
      const int hiddenDimOffset = inTokenPartId * hiddenDimPerWarp;

      const int globalTokenId = node_idx * maxNumTokensToRecvPerRank + tokenId;
      const uint8_t* tokenData =
          shmemDispatchInpTokMemObjPtr + static_cast<size_t>(globalTokenId) * dispatchXferBytes;
      const auto* tokenWeights =
          reinterpret_cast<const float*>(tokenData + dispatchHiddenBytes + indexBytes);

      if (laneId < numExpertPerToken) {
        srcPtrs[laneId] = nullptr;
        srcScales[laneId] = 0.0f;
        const index_t encodedDirectSlot =
            interNodeDispDestTokIdMap[globalTokenId * numExpertPerToken + laneId];
        if (encodedDirectSlot >= 0) {
          const uint64_t encodedSlot = static_cast<uint64_t>(encodedDirectSlot);
          const int destPe = static_cast<int>(encodedSlot / packedEntriesPerPe);
          const uint64_t packedLinearIndex =
              encodedSlot - static_cast<uint64_t>(destPe) * packedEntriesPerPe;
          auto* peerBase = standardCombineInputXMemObj->template GetAs<hip_bfloat16*>(destPe);
          srcPtrs[laneId] =
              peerBase + static_cast<size_t>(packedLinearIndex) * hiddenDim + hiddenDimOffset;
          srcScales[laneId] = tokenWeights[laneId];
        }
      }

      __syncwarp();

      core::WarpAccum<hip_bfloat16, 4>(
          reinterpret_cast<hip_bfloat16*>(rdmaBufferPtr +
                                          static_cast<size_t>(globalTokenId) * hiddenBytes) +
              hiddenDimOffset,
          srcPtrs, srcScales, numExpertPerToken, hiddenDimPerWarp);
    }

    __syncthreads();
    __threadfence_system();

    if (threadIdx.x == 0) {
      const index_t finished = atomicAdd(&interNodeChunkFlagCombine[node_idx], 1);
      if (finished + 1 == rdmaBlockNum) {
        interNodeChunkFlagCombine[node_idx] = 0;

        core::AtomicStoreSeqCstSystem(interNodeChunkFlagMemObjPtr + node_idx, uint64_t{0});

        const int proxyPe = node_idx * gpuPerNode + (rank % gpuPerNode);
        shmem::ShmemPutMemNbiSignalThreadOp(
            shmemCombineInpTokMemObj,
            static_cast<size_t>((myNode + nNodes) * maxNumTokensToRecvPerRank) * hiddenBytes,
            shmemCombineInpTokMemObj,
            static_cast<size_t>(node_idx * maxNumTokensToRecvPerRank) * hiddenBytes,
            thisNodeTokenNum * hiddenBytes,

            crossDeviceBarrierMemObj, rank * sizeof(uint64_t), 1, proxyPe, 0);
      }
    }
  }

  if (blockIdx.x == 0 && warpId == 0) {
    uint64_t barrierFlag = 0;
    uint64_t* localBarrierPtr = crossDeviceBarrierMemObj->template GetAs<uint64_t*>();
    if (laneId == 0) {
      barrierFlag = core::AtomicLoadRelaxed(crossDeviceBarrierFlag);
    }
    barrierFlag = __shfl(barrierFlag, 0);

    if ((laneId < nNodes) && (laneId != myNode)) {
      const int proxyPe = laneId * gpuPerNode + (rank % gpuPerNode);
      const uint64_t begin = wall_clock64();
      uint64_t observed = 0;
      while ((observed = core::AtomicLoadRelaxedSystem(localBarrierPtr + proxyPe)) != barrierFlag) {
        if (wall_clock64() - begin > kRecvTimeoutCycles) {
          printf(
              "Mori Error: timeout=CombineInterNodeBarrier rank=%d node=%d "
              "remote_node=%d proxy_pe=%d epoch=%llu \n",
              rank, myNode, laneId, proxyPe, static_cast<unsigned long long>(barrierFlag));
          __builtin_trap();
        }
      }
    }
  }
}

__launch_bounds__(512, 1) __global__ void EpCombineInterNodeFusedQuantChunkHcu(
    int rank, int worldSize, int gpuPerNode, int hiddenDim, int scaleDim, int maxNumInpTokenPerRank,
    int numExpertPerRank, int numExpertPerToken, int rdmaBlockNum, int curRankNumToken,

    uint64_t* interNodeChunkFlagMemObjPtr,

    const uint8_t* shmemDispatchInpTokMemObjPtr,
    mori::application::SymmMemObjPtr standardCombineInputXMemObj,
    index_t* interNodeDispDestTokIdMap, mori::application::SymmMemObjPtr shmemCombineInpTokMemObj,

    index_t* interNodeChunkFlagCombine,

    uint64_t* crossDeviceBarrierFlag, mori::application::SymmMemObjPtr crossDeviceBarrierMemObj,

    index_t* dispDestTokIdMap, const float* topkWeights) {
  if (blockIdx.x < rdmaBlockNum) {
    CombineInterNodeFusedQuantChunkHcu(
        rank, worldSize, gpuPerNode, hiddenDim, scaleDim, maxNumInpTokenPerRank, numExpertPerRank,
        numExpertPerToken, rdmaBlockNum,

        interNodeChunkFlagMemObjPtr,

        shmemDispatchInpTokMemObjPtr, standardCombineInputXMemObj, interNodeDispDestTokIdMap,
        shmemCombineInpTokMemObj,

        interNodeChunkFlagCombine, crossDeviceBarrierFlag, crossDeviceBarrierMemObj);
  } else {
    CombineIntraNodeFusedQuantChunkHcu(rank, worldSize, gpuPerNode, hiddenDim,
                                       maxNumInpTokenPerRank, numExpertPerRank, numExpertPerToken,
                                       rdmaBlockNum, curRankNumToken,

                                       dispDestTokIdMap, topkWeights,

                                       standardCombineInputXMemObj, shmemCombineInpTokMemObj);
  }
}

__launch_bounds__(512, 1) __global__
    void EpCombineAllFusedQuantChunkHcu(int rank, int worldSize, int gpuPerNode, int hiddenDim,
                                        int scaleDim, int maxNumInpTokenPerRank,
                                        int numExpertPerRank, int numExpertPerToken,
                                        int rdmaBlockNum, int curRankNumToken,

                                        const index_t* tokenIndices,  // topk_idx

                                        mori::application::SymmMemObjPtr shmemCombineInpTokMemObj,
                                        mori::application::SymmMemObjPtr shmemCombineOutTokMemObj) {
  const int thdId = threadIdx.x;
  const int laneId = thdId & (warpSize - 1);
  const int warpId = thdId / warpSize;
  const int warpNum = blockDim.x / warpSize;
  const int globalWarpId = blockIdx.x * warpNum + warpId;
  const int globalWarpNum = gridDim.x * warpNum;
  const int myPe = rank;
  const int myNode = myPe / gpuPerNode;
  const int nNodes = worldSize / gpuPerNode;
  const int finalPtrCount = max(numExpertPerToken, nNodes);
  const size_t hiddenBytes = static_cast<size_t>(hiddenDim) * sizeof(hip_bfloat16);
  const size_t combXferBytes = hiddenBytes;
  extern __shared__ char sharedMem[];
  auto** srcPtrs = reinterpret_cast<hip_bfloat16**>(sharedMem) + warpId * finalPtrCount;
  auto* stagingPtr = shmemCombineInpTokMemObj->template GetAs<uint8_t*>() +
                     static_cast<size_t>(nNodes) * maxNumInpTokenPerRank * combXferBytes;
  constexpr int warpsPerToken = 4;
  const int hiddenDimPerWarp = (hiddenDim + warpsPerToken - 1) / warpsPerToken;
  for (int i = globalWarpId; i < (curRankNumToken * warpsPerToken); i += globalWarpNum) {
    const int tokenId = i / warpsPerToken;
    const int inTokenPartId = i % warpsPerToken;
    const int hiddenDimOffset = inTokenPartId * hiddenDimPerWarp;
    const int remainingHiddenDim = hiddenDim - hiddenDimOffset;
    const int hiddenDimSize =
        remainingHiddenDim <= 0
            ? 0
            : (remainingHiddenDim < hiddenDimPerWarp ? remainingHiddenDim : hiddenDimPerWarp);
    int laneNode = nNodes;
    if (laneId < numExpertPerToken) {
      const index_t expertId = tokenIndices[tokenId * numExpertPerToken + laneId];
      if (expertId >= 0 && expertId < static_cast<index_t>(worldSize) * numExpertPerRank) {
        const int lanePe = static_cast<int>(expertId / numExpertPerRank);
        laneNode = lanePe / gpuPerNode;
      }
    }
    if (laneId < nNodes) {
      srcPtrs[laneId] = nullptr;
    }
    for (int n = 0; n < nNodes; ++n) {
      if (__any(laneNode == n) && (laneId == 0)) {
        uint8_t* base =
            stagingPtr + static_cast<size_t>(n * maxNumInpTokenPerRank + tokenId) * combXferBytes;
        srcPtrs[n] = reinterpret_cast<hip_bfloat16*>(base) + hiddenDimOffset;
      }
    }

    __syncwarp();

    core::WarpAccum<hip_bfloat16, 4>(shmemCombineOutTokMemObj->template GetAs<hip_bfloat16*>() +
                                         static_cast<size_t>(tokenId) * hiddenDim + hiddenDimOffset,
                                     srcPtrs, nullptr, nNodes, hiddenDimSize);
  }
}

// Fixed-shape final node reduction for the validated two-node H=4096 path.
// The preceding Combine kernel has already applied top-k weights and produced
// one BF16 partial per active node. This kernel only sums those node partials.
// A 16-byte transaction and a 512-element wave tile remove the pointer LDS
// setup and shorten the hot loop.
template <int kHiddenDim, int kWarpsPerToken, int kThreads>
__launch_bounds__(kThreads, 1) __global__ void EpCombineAllFusedQuantChunkHcuOpt(
    int worldSize, int gpuPerNode, int maxNumInpTokenPerRank, int numExpertPerRank,
    int numExpertPerToken, int curRankNumToken, const index_t* tokenIndices,
    mori::application::SymmMemObjPtr shmemCombineInpTokMemObj,
    mori::application::SymmMemObjPtr shmemCombineOutTokMemObj) {
  constexpr int kVecBytes = 16;
  constexpr int kVecElems = kVecBytes / sizeof(hip_bfloat16);
  constexpr int kHiddenDimPerWarp = kHiddenDim / kWarpsPerToken;
  constexpr int kElemsPerWarpIteration = kWarpSize * kVecElems;
  static_assert(kHiddenDim % kWarpsPerToken == 0);
  static_assert(kHiddenDimPerWarp % kElemsPerWarpIteration == 0);
  static_assert(kThreads % kWarpSize == 0);

  const int laneId = threadIdx.x & (kWarpSize - 1);
  const int warpId = threadIdx.x / kWarpSize;
  const int warpNum = blockDim.x / kWarpSize;
  const int globalWarpId = blockIdx.x * warpNum + warpId;
  const int globalWarpNum = gridDim.x * warpNum;
  const int totalExpertCount = worldSize * numExpertPerRank;
  constexpr int kNodeCount = 2;
  const size_t hiddenBytes = static_cast<size_t>(kHiddenDim) * sizeof(hip_bfloat16);
  const auto* stagingBase = shmemCombineInpTokMemObj->template GetAs<const uint8_t*>() +
                            static_cast<size_t>(kNodeCount) * maxNumInpTokenPerRank * hiddenBytes;
  auto* outputBase = shmemCombineOutTokMemObj->template GetAs<hip_bfloat16*>();

  for (int task = globalWarpId; task < curRankNumToken * kWarpsPerToken; task += globalWarpNum) {
    const int tokenId = task / kWarpsPerToken;
    const int tokenPart = task % kWarpsPerToken;
    const int hiddenOffset = tokenPart * kHiddenDimPerWarp;

    int laneNode = kNodeCount;
    if (laneId < numExpertPerToken) {
      const index_t expertId =
          tokenIndices[static_cast<size_t>(tokenId) * numExpertPerToken + laneId];
      if (expertId >= 0 && expertId < static_cast<index_t>(totalExpertCount)) {
        laneNode = static_cast<int>(expertId / numExpertPerRank) / gpuPerNode;
      }
    }
    const bool node0Active = __any(laneNode == 0);
    const bool node1Active = __any(laneNode == 1);

    auto* output = outputBase + static_cast<size_t>(tokenId) * kHiddenDim + hiddenOffset;
    for (int localOffset = laneId * kVecElems; localOffset < kHiddenDimPerWarp;
         localOffset += kElemsPerWarpIteration) {
      union Bf16Vec {
        int4 vector;
        hip_bfloat16 values[kVecElems];
      } source0{}, source1{}, result{};

      const size_t elementOffset =
          static_cast<size_t>(tokenId) * kHiddenDim + hiddenOffset + localOffset;
      if (node0Active) {
        source0.vector =
            *reinterpret_cast<const int4*>(stagingBase + elementOffset * sizeof(hip_bfloat16));
      }
      if (node1Active) {
        const size_t node1ByteOffset = static_cast<size_t>(maxNumInpTokenPerRank) * hiddenBytes;
        source1.vector = *reinterpret_cast<const int4*>(stagingBase + node1ByteOffset +
                                                        elementOffset * sizeof(hip_bfloat16));
      }

#pragma unroll
      for (int element = 0; element < kVecElems; ++element) {
        float sum = 0.0f;
        if (node0Active) sum += static_cast<float>(source0.values[element]);
        if (node1Active) sum += static_cast<float>(source1.values[element]);
        result.values[element] = hip_bfloat16(sum);
      }
      *reinterpret_cast<int4*>(output + localOffset) = result.vector;
    }
  }
}

void LaunchBf16PackedCountCopyToUncached(
    int worldSize, int hiddenDim, int maxNumInpTokenPerRank, int numExpertPerRank,
    int numExpertPerToken, int curRankNumToken, int* packedRecvCount,
    mori::application::SymmMemObjPtr cachedCombineInputXMemObj,
    mori::application::SymmMemObjPtr uncachedCombineInputXMemObj, hipStream_t stream) {
  if (!cachedCombineInputXMemObj.IsValid() || !uncachedCombineInputXMemObj.IsValid() ||
      packedRecvCount == nullptr) {
    throw std::invalid_argument("packed-count copy Combine buffers are not initialized");
  }
  if (worldSize <= 0 || hiddenDim <= 0 || maxNumInpTokenPerRank <= 0 || numExpertPerRank <= 0 ||
      numExpertPerToken <= 0 || curRankNumToken <= 0 || curRankNumToken > maxNumInpTokenPerRank ||
      hiddenDim % 8 != 0) {
    throw std::invalid_argument("invalid packed-count copy Combine launch configuration");
  }

  const int maxTokensPerExpert = worldSize * maxNumInpTokenPerRank;
  const int expectedRows = std::max(1, curRankNumToken * numExpertPerToken);
  const int activeBlocks = std::min(expectedRows, std::min(512, std::max(64, expectedRows)));

  const auto* copySource = cachedCombineInputXMemObj->template GetAs<const hip_bfloat16*>();
  auto* copyDestination = uncachedCombineInputXMemObj->template GetAs<hip_bfloat16*>();

  Bf16PackedValidRowCopyKernel<256, 4><<<dim3(activeBlocks), dim3(256), 0, stream>>>(
      hiddenDim, maxTokensPerExpert, numExpertPerRank, packedRecvCount, copySource,
      copyDestination);
}

namespace {
void LaunchCombineSyncV0WithSystemFlush(
    int rank, int gpuPerNode, int numExpertPerRank, uint64_t* crossDeviceBarrierFlag,
    mori::application::SymmMemObjPtr crossDeviceBarrierMemObj,
    mori::application::SymmMemObjPtr standardPackedRecvCountMemObj, hipStream_t stream) {
  void* args[] = {
      &rank,
      &gpuPerNode,
      &numExpertPerRank,
      &crossDeviceBarrierFlag,
      &crossDeviceBarrierMemObj,
      &standardPackedRecvCountMemObj,
  };
  duLaunchConfig_t config{};
  config.beginCache = duFlushScopeSystem;
  config.endCache = duFlushScopeNone;
  const hipError_t error = duLaunchKernel(reinterpret_cast<const void*>(CombineSync_v0), dim3(1),
                                          dim3(64), args, 0, stream, &config);
  if (error != hipSuccess) {
    throw std::runtime_error(
        std::string("ChunkedSync CombineSync_v0 L2/HDP flush launch failed: ") +
        hipGetErrorString(error));
  }
}
}  // namespace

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
    dim3 grid, dim3 block, hipStream_t stream) {
  if (hiddenDim <= 0 || hiddenDim % 4 != 0 || grid.x <= 1 ||
      grid.x > static_cast<unsigned>(INT32_MAX / 16) || grid.y != 1 || grid.z != 1 ||
      block.y != 1 || block.z != 1 || block.x != 512 || rdmaBlockNum <= 0 ||
      rdmaBlockNum >= static_cast<int>(grid.x) || curRankNumToken <= 0 ||
      curRankNumToken > maxNumInpTokenPerRank) {
    throw std::invalid_argument("invalid ChunkedSync Dispatch launch configuration");
  }
  LaunchEpDispatchCopyToStagingQuantFused(
      hiddenDim, dispatchQuantType, quantGroupSize, rank, numExpertPerToken, maxNumInpTokenPerRank,
      curRankNumToken, inpTokenBuf, tokenIndices, weightsBuf, scaleDim, scaleTypeSize,
      sizeof(hip_bfloat16), shmemStagingTokMemObj->localPtr, static_cast<int>(block.x), stream);
  if (enableDispatchOverlap) {
    DispatchIpcRdma<<<grid, block, 0, stream>>>(
        rank, worldSize, gpuPerNode, hiddenDim, scaleDim, maxNumInpTokenPerRank, numExpertPerRank,
        numExpertPerToken, rdmaBlockNum, curRankNumToken, shmemStagingTokMemObj, dispDestTokIdMap,
        interNodeDispDestTokIdMap, interNodeChunkFlagMemObj, shmemDispatchInpTokMemObj,
        standardPackedRecvXMemObj, standardPackedRecvScalesMemObj, standardPackedRecvCountMemObj,
        standardPackedRecvSrcInfoMemObj);
  } else {
    EpDispatchInterNodeFusedQuantChunkHcu<<<grid, block, 0, stream>>>(
        rank, worldSize, gpuPerNode, hiddenDim, scaleDim, maxNumInpTokenPerRank, numExpertPerRank,
        numExpertPerToken, rdmaBlockNum, curRankNumToken, shmemStagingTokMemObj,
        shmemDispatchInpTokMemObj, interNodeChunkFlagMemObj, dispDestTokIdMap,
        standardPackedRecvXMemObj, standardPackedRecvScalesMemObj, standardPackedRecvCountMemObj,
        standardPackedRecvSrcInfoMemObj);
    EpDispatchRdmaRecvHCU<<<grid, block, 0, stream>>>(
        rank, worldSize, gpuPerNode, hiddenDim, scaleDim, maxNumInpTokenPerRank, numExpertPerRank,
        numExpertPerToken, rdmaBlockNum, curRankNumToken, shmemDispatchInpTokMemObj,
        interNodeChunkFlagMemObj, interNodeDispDestTokIdMap, standardPackedRecvXMemObj,
        standardPackedRecvScalesMemObj, standardPackedRecvCountMemObj,
        standardPackedRecvSrcInfoMemObj);
  }
  DispatchSync_v0<<<1, 64, 0, stream>>>(rank, worldSize, gpuPerNode, numExpertPerRank,
                                        maxNumInpTokenPerRank, interNodeChunkFlagMemObj,
                                        standardDispatchSyncMemObj, crossDeviceBarrierFlag);
}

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
    hipStream_t stream) {
  if (hiddenDim <= 0 || hiddenDim % 4 != 0 || grid.x <= 1 ||
      grid.x > static_cast<unsigned>(INT32_MAX / 16) || grid.y != 1 || grid.z != 1 ||
      block.y != 1 || block.z != 1 || block.x != 512 || rdmaBlockNum <= 0 ||
      rdmaBlockNum >= static_cast<int>(grid.x) || curRankNumToken <= 0 ||
      curRankNumToken > maxNumInpTokenPerRank) {
    throw std::invalid_argument("invalid ChunkedSync Combine launch configuration");
  }
  auto expertInput = standardCombineInputXMemObj;
  if (combineMode == ChunkedSyncCombineMode::CopyToUncached) {
    LaunchBf16PackedCountCopyToUncached(
        worldSize, hiddenDim, maxNumInpTokenPerRank, numExpertPerRank, numExpertPerToken,
        curRankNumToken, standardPackedRecvCountMemObj->template GetAs<int*>(),
        standardCombineInputXMemObj, standardCombineUncachedInputXMemObj, stream);
    expertInput = standardCombineUncachedInputXMemObj;
  }
  if (combineMode == ChunkedSyncCombineMode::L2Flush) {
    LaunchCombineSyncV0WithSystemFlush(rank, gpuPerNode, numExpertPerRank, crossDeviceBarrierFlag,
                                       crossDeviceBarrierMemObj, standardPackedRecvCountMemObj,
                                       stream);
  } else {
    CombineSync_v0<<<1, 64, 0, stream>>>(rank, gpuPerNode, numExpertPerRank, crossDeviceBarrierFlag,
                                         crossDeviceBarrierMemObj, standardPackedRecvCountMemObj);
  }
  const int warps = static_cast<int>(block.x) / 64;
  const size_t mainBytes =
      static_cast<size_t>(warps) * numExpertPerToken * (sizeof(hip_bfloat16*) + sizeof(float));
  EpCombineInterNodeFusedQuantChunkHcu<<<grid, block, mainBytes, stream>>>(
      rank, worldSize, gpuPerNode, hiddenDim, scaleDim, maxNumInpTokenPerRank, numExpertPerRank,
      numExpertPerToken, rdmaBlockNum, curRankNumToken,
      interNodeChunkFlagMemObj->template GetAs<uint64_t*>(),
      shmemDispatchInpTokMemObj->template GetAs<const uint8_t*>(), expertInput,
      interNodeDispDestTokIdMap, shmemCombineInpTokMemObj, interNodeChunkFlagCombine,
      crossDeviceBarrierFlag, crossDeviceBarrierMemObj, dispDestTokIdMap, topkWeights);
  const bool useFinalReduceOpt =
      worldSize / gpuPerNode == 2 && hiddenDim == 4096 && numExpertPerToken <= kWarpSize;
  if (useFinalReduceOpt) {
    constexpr int kFinalWarpsPerToken = 8;
    constexpr int kFinalThreads = 512;
    constexpr int kFinalWarpsPerBlock = kFinalThreads / kWarpSize;
    const int finalBlocks =
        (kFinalWarpsPerToken * curRankNumToken + kFinalWarpsPerBlock - 1) / kFinalWarpsPerBlock;
    EpCombineAllFusedQuantChunkHcuOpt<4096, kFinalWarpsPerToken, kFinalThreads>
        <<<dim3(finalBlocks), dim3(kFinalThreads), 0, stream>>>(
            worldSize, gpuPerNode, maxNumInpTokenPerRank, numExpertPerRank, numExpertPerToken,
            curRankNumToken, tokenIndices, shmemCombineInpTokMemObj, shmemCombineOutTokMemObj);
  } else {
    const size_t finalBytes = static_cast<size_t>(warps) *
                              std::max(numExpertPerToken, worldSize / gpuPerNode) *
                              sizeof(hip_bfloat16*);
    const int finalBlocks = (4 * curRankNumToken + warps - 1) / warps;
    EpCombineAllFusedQuantChunkHcu<<<dim3(finalBlocks), block, finalBytes, stream>>>(
        rank, worldSize, gpuPerNode, hiddenDim, scaleDim, maxNumInpTokenPerRank, numExpertPerRank,
        numExpertPerToken, rdmaBlockNum, curRankNumToken, tokenIndices, shmemCombineInpTokMemObj,
        shmemCombineOutTokMemObj);
  }
}

}  // namespace chunkedSyncQuantSingle
}  // namespace hcu
}  // namespace moe
}  // namespace mori
