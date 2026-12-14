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

#include "src/ops/dispatch_combine/hcu_chunked_sync_bf16.hpp"

#include "mori/core/core.hpp"
#include "mori/shmem/shmem.hpp"

namespace mori {
namespace moe {
namespace hcu {
namespace chunkedSyncBf16 {

#define MORI_HCU_DECLARE_WARP_INDEX_VARS                  \
  const int thdId = threadIdx.x;                          \
  const int laneId = thdId & (warpSize - 1);              \
  const int warpId = thdId / warpSize;                    \
  const int warpNum = blockDim.x / warpSize;              \
  const int globalWarpId = blockIdx.x * warpNum + warpId; \
  const int globalWarpNum = gridDim.x * warpNum

#define MORI_HCU_DECLARE_BF16_DISPATCH_LAYOUT(hidden_dim, topk)                      \
  const size_t hiddenBytes = static_cast<size_t>(hidden_dim) * sizeof(hip_bfloat16); \
  const size_t indexBytes = static_cast<size_t>(topk) * sizeof(index_t);             \
  const size_t weightBytes = static_cast<size_t>(topk) * sizeof(float);              \
  const size_t srcTokenIdBytes = sizeof(index_t);                                    \
  const size_t xferBytes = hiddenBytes + indexBytes + weightBytes + srcTokenIdBytes
__launch_bounds__(1024, 1) __global__
    void EpDispatchCopyToStagingBf16Hcu(int rank, int numExpertPerToken, int maxNumInpTokenPerRank,

                                        int curRankNumToken, int hiddenDim,
                                        const hip_bfloat16* __restrict__ inpTokenBuf,
                                        const index_t* __restrict__ tokenIndices,
                                        const float* __restrict__ weightsBuf,

                                        void* __restrict__ shmemStagingTokMemObj) {
  MORI_HCU_DECLARE_WARP_INDEX_VARS;

  if (curRankNumToken == 0) return;

  MORI_HCU_DECLARE_BF16_DISPATCH_LAYOUT(hiddenDim, numExpertPerToken);
  const size_t indexOffset = hiddenBytes;
  const size_t weightOffset = indexOffset + indexBytes;
  const size_t srcTokenIdOffset = weightOffset + weightBytes;

  const int warpsPerToken = (globalWarpNum + curRankNumToken - 1) / curRankNumToken;
  const int hiddenDimPerWarp = (hiddenDim + warpsPerToken - 1) / warpsPerToken;
  auto* stagingPtr = reinterpret_cast<uint8_t*>(shmemStagingTokMemObj);
  auto* inputPtr = reinterpret_cast<const uint8_t*>(inpTokenBuf);

  for (int i = globalWarpId; i < (curRankNumToken * warpsPerToken); i += globalWarpNum) {
    const int tokenId = i / warpsPerToken;
    const int inTokenPartId = i % warpsPerToken;
    const int hiddenDimOffset = inTokenPartId * hiddenDimPerWarp;
    const int remainingHiddenDim = hiddenDim - hiddenDimOffset;
    const int hiddenDimSize =
        remainingHiddenDim <= 0
            ? 0
            : (remainingHiddenDim < hiddenDimPerWarp ? remainingHiddenDim : hiddenDimPerWarp);

    const size_t stagingTokOffset = static_cast<size_t>(tokenId) * xferBytes;
    core::WarpCopy<uint8_t, 4>(
        stagingPtr + stagingTokOffset + static_cast<size_t>(hiddenDimOffset) * sizeof(hip_bfloat16),
        inputPtr + static_cast<size_t>(tokenId) * hiddenBytes +
            static_cast<size_t>(hiddenDimOffset) * sizeof(hip_bfloat16),
        static_cast<size_t>(hiddenDimSize) * sizeof(hip_bfloat16));

    if (inTokenPartId != 0) continue;

    if (laneId < numExpertPerToken) {
      reinterpret_cast<index_t*>(stagingPtr + stagingTokOffset + indexOffset)[laneId] =
          tokenIndices[tokenId * numExpertPerToken + laneId];
      reinterpret_cast<float*>(stagingPtr + stagingTokOffset + weightOffset)[laneId] =
          weightsBuf[tokenId * numExpertPerToken + laneId];
    }
    if (laneId == 0) {
      reinterpret_cast<index_t*>(stagingPtr + stagingTokOffset + srcTokenIdOffset)[0] =
          tokenId + rank * maxNumInpTokenPerRank;
    }
  }
}

__forceinline__ __device__ void DispatchIntraNode(
    int rank, int worldSize, int gpuPerNode, int hiddenDim, int maxNumInpTokenPerRank,
    int numExpertPerRank, int numExpertPerToken, int rdmaBlockNum, int curRankNumToken,
    const index_t* tokenIndices, const hip_bfloat16* inpTokenBuf, const float* weightsBuf,
    index_t* destPeTokenCounter, index_t* dispDestTokIdMap,
    mori::application::SymmMemObjPtr shmemDispatchOutTokMemObj,
    mori::application::SymmMemObjPtr shmemDispatchOutWeightsMemObj,
    mori::application::SymmMemObjPtr shmemOutIndicesMemObj,
    mori::application::SymmMemObjPtr dispTokOffsetMemObj,
    mori::application::SymmMemObjPtr dispTokIdToSrcTokIdMemObj) {
  const int laneId = threadIdx.x & (warpSize - 1);
  const int warpId = threadIdx.x / warpSize;
  const int warpNum = blockDim.x / warpSize;
  const int myNode = rank / gpuPerNode;
  const int maxTokensToRecvPerRank = worldSize * maxNumInpTokenPerRank;
  const int nullTokenId = worldSize * maxTokensToRecvPerRank;
  const size_t hiddenBytes = static_cast<size_t>(hiddenDim) * sizeof(hip_bfloat16);

  const int blockOffset = rdmaBlockNum;
  const int xgmiBlockNum = gridDim.x - rdmaBlockNum;
  const int tokenPerBlock = (curRankNumToken + xgmiBlockNum - 1) / xgmiBlockNum;
  const int startTokenIdx = (blockIdx.x - blockOffset) * tokenPerBlock;
  const int endTokenIdx = min(startTokenIdx + tokenPerBlock, curRankNumToken);

  int localPeTokenCounter = 0;
  const auto* localTokenPtr = reinterpret_cast<const uint8_t*>(inpTokenBuf);
  for (int i = warpId; i < (endTokenIdx - startTokenIdx) * numExpertPerToken; i += warpNum) {
    const int tokenId = i / numExpertPerToken + startTokenIdx;
    const int inTokenExpertId = i % numExpertPerToken;
    const index_t destinationExpert = tokenIndices[tokenId * numExpertPerToken + inTokenExpertId];
    if (destinationExpert < 0) {
      if (laneId == 0) {
        dispDestTokIdMap[tokenId * numExpertPerToken + inTokenExpertId] = index_t{-1};
      }
      continue;
    }
    const int destPe = destinationExpert / numExpertPerRank;
    const int destNode = destPe / gpuPerNode;

    int lanePe = -1;
    if (laneId < numExpertPerToken) {
      const index_t laneExpert = tokenIndices[tokenId * numExpertPerToken + laneId];
      if (laneExpert >= 0) lanePe = laneExpert / numExpertPerRank;
    }

    if (destNode == myNode) {
      if (__any((laneId < inTokenExpertId) && (destPe == lanePe))) {
        if (laneId == 0) {
          dispDestTokIdMap[tokenId * numExpertPerToken + inTokenExpertId] = nullTokenId;
        }
        continue;
      }

      index_t destTokId = 0;
      if (laneId == 0) {
        destTokId = atomicAdd(dispTokOffsetMemObj->template GetAs<index_t*>(destPe), 1);
        dispDestTokIdMap[tokenId * numExpertPerToken + inTokenExpertId] =
            destPe * maxTokensToRecvPerRank + destTokId;
        core::AtomicStoreRelaxedSystem(
            dispTokIdToSrcTokIdMemObj->template GetAs<index_t*>(destPe) + destTokId,
            rank * maxNumInpTokenPerRank + tokenId);
      }

      if (laneId == (destPe % gpuPerNode)) {
        localPeTokenCounter++;
      }
      destTokId = __shfl(destTokId, 0);

      auto* remoteTokenPtr = shmemDispatchOutTokMemObj->template GetAs<uint8_t*>(destPe);
      core::WarpCopy<uint8_t, 4>(remoteTokenPtr + static_cast<size_t>(destTokId) * hiddenBytes,
                                 localTokenPtr + static_cast<size_t>(tokenId) * hiddenBytes,
                                 hiddenBytes);

      if (laneId < numExpertPerToken) {
        shmemOutIndicesMemObj->template GetAs<index_t*>(
            destPe)[destTokId * numExpertPerToken + laneId] =
            tokenIndices[tokenId * numExpertPerToken + laneId];
        shmemDispatchOutWeightsMemObj->template GetAs<float*>(
            destPe)[destTokId * numExpertPerToken + laneId] =
            weightsBuf[tokenId * numExpertPerToken + laneId];
      }
    }
  }

  if (laneId < gpuPerNode) {
    const int destPe = myNode * gpuPerNode + laneId;
    atomicAdd(destPeTokenCounter + destPe, localPeTokenCounter);
  }
}

__forceinline__ __device__ void DispatchInterNodeLLSend(
    int rank, int worldSize, int gpuPerNode, int hiddenDim, int maxNumInpTokenPerRank,
    int numExpertPerRank, int numExpertPerToken, int rdmaBlockNum, int curRankNumToken,
    int numQpPerPe, const index_t* tokenIndices, index_t* dispDestTokIdMap,
    index_t* blockFlagCounter, uint32_t* interNodeBlocksBarrier, index_t* interNodeDispSendMap,
    mori::application::SymmMemObjPtr shmemDispatchInpTokMemObj,
    mori::application::SymmMemObjPtr shmemStagingTokMemObj,
    mori::application::SymmMemObjPtr interNodeChunkFlagMemObj,
    mori::application::SymmMemObjPtr nodeRecvTokenNumMemObj) {
  const int laneId = threadIdx.x & (warpSize - 1);
  const int warpId = threadIdx.x / warpSize;
  const int warpNum = blockDim.x / warpSize;
  const int myNode = rank / gpuPerNode;
  const int nNodes = worldSize / gpuPerNode;
  const int maxTokensToRecvPerRank = worldSize * maxNumInpTokenPerRank;
  const int nullTokenId = worldSize * maxTokensToRecvPerRank;
  const size_t hiddenBytes = static_cast<size_t>(hiddenDim) * sizeof(hip_bfloat16);
  const size_t indexBytes = static_cast<size_t>(numExpertPerToken) * sizeof(index_t);
  const size_t weightBytes = static_cast<size_t>(numExpertPerToken) * sizeof(float);
  const size_t xferBytes = hiddenBytes + indexBytes + weightBytes + sizeof(index_t);

  const int maxChunkNum = core::CeilDiv(maxNumInpTokenPerRank, warpSize);
  const int totalChunkNum = core::CeilDiv(curRankNumToken, warpSize);
  const int blockChunkNum = core::CeilDiv(totalChunkNum, rdmaBlockNum);
  const int chunkStartTokenIdx = blockChunkNum * blockIdx.x * warpSize;
  const int chunkEndTokenIdx = min(chunkStartTokenIdx + blockChunkNum * warpSize, curRankNumToken);

  for (int i = warpId; i < nNodes; i += warpNum) {
    if (i == myNode) continue;
    const int proxyPe = i * gpuPerNode + (rank % gpuPerNode);

    for (int tokenId = chunkStartTokenIdx + laneId; tokenId < chunkEndTokenIdx;
         tokenId += warpSize) {
      bool shouldSend = false;
      for (int e = 0; e < numExpertPerToken; e++) {
        const index_t destinationExpert = tokenIndices[tokenId * numExpertPerToken + e];
        if (destinationExpert < 0) continue;
        const int destNode = destinationExpert / numExpertPerRank / gpuPerNode;
        if (destNode == i) {
          shouldSend |= true;
          dispDestTokIdMap[tokenId * numExpertPerToken + e] = nullTokenId;
        }
      }

      index_t flagSlotId = 0;
      if (laneId == 0) {
        flagSlotId = atomicAdd(blockFlagCounter + i, 1);
      }
      flagSlotId = __shfl(flagSlotId, 0);

      const index_t destTokId = flagSlotId * warpSize + laneId;
      const size_t remoteIdx = myNode * static_cast<size_t>(maxNumInpTokenPerRank) + destTokId;
      if (laneId == 0) {
        const index_t tokenNum = min(tokenId + warpSize, chunkEndTokenIdx) - tokenId;
        const size_t stagingTokOffset = static_cast<size_t>(tokenId) * xferBytes;
        const int qpId = (tokenId / warpSize) % numQpPerPe;
        shmem::ShmemPutMemNbiSignalThreadOp(
            shmemDispatchInpTokMemObj, remoteIdx * xferBytes, shmemStagingTokMemObj,
            stagingTokOffset, tokenNum * xferBytes, interNodeChunkFlagMemObj,
            static_cast<size_t>(myNode * maxChunkNum + flagSlotId) * sizeof(uint64_t), tokenNum + 1,
            proxyPe, qpId);
      }

      if (shouldSend) {
        interNodeDispSendMap[nNodes * tokenId + i] = destTokId;
      }
    }
  }

  int finishedWarp = 0;
  if (laneId == 0) {
    finishedWarp = atomicAdd(&interNodeBlocksBarrier[1], 1);
  }
  finishedWarp = __shfl(finishedWarp, 0);
  if ((finishedWarp + 1) == (rdmaBlockNum * warpNum)) {
    for (int i = 0; i < nNodes; ++i) {
      if (i == myNode) continue;
      const int proxyPe = i * gpuPerNode + (rank % gpuPerNode);
      uint64_t numTokenSignal =
          __hip_atomic_load(blockFlagCounter + i, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      numTokenSignal = numTokenSignal * warpSize + 1;
      if (laneId == 0) {
        mori::shmem::ShmemAtomicUint64NonFetchThreadOp(
            nodeRecvTokenNumMemObj, myNode * sizeof(uint64_t), numTokenSignal, proxyPe, 0);
      }
    }

    if (laneId == 0) {
      interNodeBlocksBarrier[1] = 0;
    }
  }
}

__forceinline__ __device__ void DispatchInterNodeLLRecv(
    int rank, int worldSize, int gpuPerNode, int hiddenDim, int maxNumInpTokenPerRank,
    int numExpertPerRank, int numExpertPerToken, int rdmaBlockNum, index_t* destPeTokenCounter,
    index_t* interNodeDispDestTokIdMap, mori::application::SymmMemObjPtr shmemDispatchInpTokMemObj,
    mori::application::SymmMemObjPtr shmemDispatchOutTokMemObj,
    mori::application::SymmMemObjPtr shmemDispatchOutWeightsMemObj,
    mori::application::SymmMemObjPtr shmemOutIndicesMemObj,
    mori::application::SymmMemObjPtr dispTokOffsetMemObj,
    mori::application::SymmMemObjPtr dispTokIdToSrcTokIdMemObj,
    mori::application::SymmMemObjPtr interNodeChunkFlagMemObj,
    mori::application::SymmMemObjPtr nodeRecvTokenNumMemObj) {
  const int laneId = threadIdx.x & (warpSize - 1);
  const int warpId = threadIdx.x / warpSize;
  const int warpNum = blockDim.x / warpSize;
  const int globalWarpId = blockIdx.x * warpNum + warpId;
  const int myNode = rank / gpuPerNode;
  const int nNodes = worldSize / gpuPerNode;
  const int maxTokensToRecvPerRank = worldSize * maxNumInpTokenPerRank;
  const int nullTokenId = worldSize * maxTokensToRecvPerRank;
  const size_t hiddenBytes = static_cast<size_t>(hiddenDim) * sizeof(hip_bfloat16);
  const size_t indexBytes = static_cast<size_t>(numExpertPerToken) * sizeof(index_t);
  const size_t weightBytes = static_cast<size_t>(numExpertPerToken) * sizeof(float);
  const size_t xferBytes = hiddenBytes + indexBytes + weightBytes + sizeof(index_t);

  const int maxChunkNum = core::CeilDiv(maxNumInpTokenPerRank, warpSize);
  uint64_t* chunkFlag = interNodeChunkFlagMemObj->template GetAs<uint64_t*>();
  uint64_t* nodeRecvTokenNum = nodeRecvTokenNumMemObj->template GetAs<uint64_t*>();
  uint8_t* stagingPtr = shmemDispatchInpTokMemObj->template GetAs<uint8_t*>();

  int localPeTokenCounter = 0;
  for (int i = globalWarpId; i < maxNumInpTokenPerRank * numExpertPerToken * (nNodes - 1);
       i += rdmaBlockNum * warpNum) {
    const int expertId = i % numExpertPerToken;
    const int tokenId = i / numExpertPerToken % maxNumInpTokenPerRank;
    const int nodeId = i / numExpertPerToken / maxNumInpTokenPerRank;

    const int node = (myNode + 1 + nodeId) % nNodes;
    const int k = tokenId / warpSize;
    const int startTokenIdx = k * warpSize;

    uint64_t thisChunkTokenNum = 0;
    index_t nodeFlag = 0;
    if (laneId == 0) {
      while (1) {
        thisChunkTokenNum = core::AtomicLoadRelaxedSystem(&chunkFlag[node * maxChunkNum + k]);
        if (thisChunkTokenNum > 0) break;

        nodeFlag = core::AtomicLoadRelaxedSystem(&nodeRecvTokenNum[node]);
        if ((nodeFlag > 0) && (startTokenIdx >= (nodeFlag - 1))) {
          thisChunkTokenNum = 1;
          break;
        }
      }
    }

    thisChunkTokenNum = __shfl(thisChunkTokenNum, 0) - 1;
    const int endTokenIdx = startTokenIdx + thisChunkTokenNum;
    if (tokenId >= endTokenIdx) continue;

    const int globalTokenId = node * maxNumInpTokenPerRank + tokenId;
    const auto* indices = reinterpret_cast<const index_t*>(
        stagingPtr + static_cast<size_t>(globalTokenId) * xferBytes + hiddenBytes);
    const auto* weights = reinterpret_cast<const float*>(
        stagingPtr + static_cast<size_t>(globalTokenId) * xferBytes + hiddenBytes + indexBytes);
    index_t laneExpert = index_t{-1};
    int lanePe = -1;
    if (laneId < numExpertPerToken) {
      laneExpert = indices[laneId];
      if (laneExpert >= 0) lanePe = laneExpert / numExpertPerRank;
    }
    const index_t srcTokId = reinterpret_cast<const index_t*>(
        stagingPtr + static_cast<size_t>(globalTokenId) * xferBytes + hiddenBytes + indexBytes +
        weightBytes)[0];

    const index_t destinationExpert = __shfl(laneExpert, expertId);
    if (destinationExpert < 0) {
      if (laneId == 0) {
        interNodeDispDestTokIdMap[globalTokenId * numExpertPerToken + expertId] = index_t{-1};
      }
      continue;
    }
    const int destPe = destinationExpert / numExpertPerRank;
    const int destNode = destPe / gpuPerNode;
    const bool shouldSkip =
        (destNode != myNode) || __any((laneId < expertId) && (destPe == lanePe));
    if (shouldSkip) {
      if (laneId == 0) {
        interNodeDispDestTokIdMap[globalTokenId * numExpertPerToken + expertId] = nullTokenId;
      }
      continue;
    }

    int destTokId = 0;
    if (laneId == 0) {
      destTokId = atomicAdd(dispTokOffsetMemObj->template GetAs<index_t*>(destPe), 1);
      interNodeDispDestTokIdMap[globalTokenId * numExpertPerToken + expertId] =
          destPe * maxTokensToRecvPerRank + destTokId;
      dispTokIdToSrcTokIdMemObj->template GetAs<index_t*>(destPe)[destTokId] = srcTokId;
    }
    if ((destPe % gpuPerNode) == laneId) {
      localPeTokenCounter++;
    }
    destTokId = __shfl(destTokId, 0);

    core::WarpCopy<uint8_t, 4>(shmemDispatchOutTokMemObj->template GetAs<uint8_t*>(destPe) +
                                   static_cast<size_t>(destTokId) * hiddenBytes,
                               stagingPtr + static_cast<size_t>(globalTokenId) * xferBytes,
                               hiddenBytes);
    if (laneId < numExpertPerToken) {
      shmemOutIndicesMemObj->template GetAs<index_t*>(
          destPe)[destTokId * numExpertPerToken + laneId] = indices[laneId];
      shmemDispatchOutWeightsMemObj->template GetAs<float*>(
          destPe)[destTokId * numExpertPerToken + laneId] = weights[laneId];
    }
  }

  if (laneId < gpuPerNode) {
    const int destPe = myNode * gpuPerNode + laneId;
    atomicAdd(destPeTokenCounter + destPe, localPeTokenCounter);
  }
}

__forceinline__ __device__ void DispatchSync(
    int rank, int gpuPerNode, uint32_t* dispatchGridBarrier, uint32_t* combineGridBarrier,
    index_t* destPeTokenCounter, index_t* totalRecvTokenNum, uint64_t* crossDeviceBarrierFlag,
    mori::application::SymmMemObjPtr recvTokenNumMemObj,
    mori::application::SymmMemObjPtr dispTokOffsetMemObj) {
  const int laneId = threadIdx.x & (warpSize - 1);
  const int warpNum = blockDim.x / warpSize;
  const int globalWarpNum = gridDim.x * warpNum;
  const int myPe = rank;
  const int myNode = myPe / gpuPerNode;

  const int nodePeOffset = myNode * gpuPerNode;
  int finishedWarp = 0;
  if (laneId == 0) {
    finishedWarp = atomicAdd(dispatchGridBarrier, 1);
  }
  finishedWarp = __shfl(finishedWarp, 0);
  if ((finishedWarp + 1) == globalWarpNum) {
    if (laneId < gpuPerNode) {
      const int destPe = myNode * gpuPerNode + laneId;
      const index_t numTokenSignal = core::AtomicLoadSeqCstSystem(destPeTokenCounter + destPe) + 1;
      index_t* signal = recvTokenNumMemObj->template GetAs<index_t*>(destPe) + myPe;
      core::AtomicStoreSeqCstSystem(signal, numTokenSignal);
    }
    if (laneId == 0) {
      dispatchGridBarrier[0] = 0;
    }

    index_t* recvTokenNums = recvTokenNumMemObj->template GetAs<index_t*>();
    for (int destPe = nodePeOffset + laneId; destPe < (nodePeOffset + gpuPerNode);
         destPe += warpSize) {
      index_t* signal = recvTokenNums + destPe;
      const index_t recvTokenNum = shmem::ShmemInt32WaitUntilGreaterThan(signal, 0) - 1;
      atomicAdd(totalRecvTokenNum, recvTokenNum);
      __threadfence_system();
      core::AtomicStoreSeqCstSystem(signal, 0);
      core::AtomicStoreSeqCstSystem(destPeTokenCounter + destPe, 0);
    }

    if (laneId == 0) {
      dispTokOffsetMemObj->template GetAs<index_t*>()[0] = 0;
      atomicAdd(crossDeviceBarrierFlag, 1);
      combineGridBarrier[1] = 0;
    }
  }
}

__launch_bounds__(1024, 1) __global__ void EpDispatchInterNodeV1KernelLowLatencyBf16Hcu(
    int rank, int worldSize, int gpuPerNode, int hiddenDim, int maxNumInpTokenPerRank,
    int numExpertPerRank, int numExpertPerToken, int rdmaBlockNum, int curRankNumToken,
    int numQpPerPe, const index_t* tokenIndices, const hip_bfloat16* inpTokenBuf,
    const float* weightsBuf, uint32_t* dispatchGridBarrier, uint32_t* combineGridBarrier,
    index_t* destPeTokenCounter, index_t* dispDestTokIdMap, index_t* totalRecvTokenNum,
    uint64_t* crossDeviceBarrierFlag, index_t* blockFlagCounter, uint32_t* interNodeBlocksBarrier,
    index_t* interNodeDispDestTokIdMap, index_t* interNodeDispSendMap,
    mori::application::SymmMemObjPtr shmemDispatchInpTokMemObj,
    mori::application::SymmMemObjPtr shmemStagingTokMemObj,
    mori::application::SymmMemObjPtr shmemDispatchOutTokMemObj,
    mori::application::SymmMemObjPtr shmemDispatchOutWeightsMemObj,
    mori::application::SymmMemObjPtr shmemOutIndicesMemObj,
    mori::application::SymmMemObjPtr recvTokenNumMemObj,
    mori::application::SymmMemObjPtr dispTokOffsetMemObj,
    mori::application::SymmMemObjPtr dispTokIdToSrcTokIdMemObj,
    mori::application::SymmMemObjPtr interNodeChunkFlagMemObj,
    mori::application::SymmMemObjPtr nodeRecvTokenNumMemObj) {
  if (blockIdx.x < rdmaBlockNum) {
    DispatchInterNodeLLSend(rank, worldSize, gpuPerNode, hiddenDim, maxNumInpTokenPerRank,
                            numExpertPerRank, numExpertPerToken, rdmaBlockNum, curRankNumToken,
                            numQpPerPe, tokenIndices, dispDestTokIdMap, blockFlagCounter,
                            interNodeBlocksBarrier, interNodeDispSendMap, shmemDispatchInpTokMemObj,
                            shmemStagingTokMemObj, interNodeChunkFlagMemObj,
                            nodeRecvTokenNumMemObj);
    DispatchInterNodeLLRecv(rank, worldSize, gpuPerNode, hiddenDim, maxNumInpTokenPerRank,
                            numExpertPerRank, numExpertPerToken, rdmaBlockNum, destPeTokenCounter,
                            interNodeDispDestTokIdMap, shmemDispatchInpTokMemObj,
                            shmemDispatchOutTokMemObj, shmemDispatchOutWeightsMemObj,
                            shmemOutIndicesMemObj, dispTokOffsetMemObj, dispTokIdToSrcTokIdMemObj,
                            interNodeChunkFlagMemObj, nodeRecvTokenNumMemObj);
  } else {
    DispatchIntraNode(rank, worldSize, gpuPerNode, hiddenDim, maxNumInpTokenPerRank,
                      numExpertPerRank, numExpertPerToken, rdmaBlockNum, curRankNumToken,
                      tokenIndices, inpTokenBuf, weightsBuf, destPeTokenCounter, dispDestTokIdMap,
                      shmemDispatchOutTokMemObj, shmemDispatchOutWeightsMemObj,
                      shmemOutIndicesMemObj, dispTokOffsetMemObj, dispTokIdToSrcTokIdMemObj);
  }

  DispatchSync(rank, gpuPerNode, dispatchGridBarrier, combineGridBarrier, destPeTokenCounter,
               totalRecvTokenNum, crossDeviceBarrierFlag, recvTokenNumMemObj, dispTokOffsetMemObj);
}

__launch_bounds__(1024, 1) __global__ void EpDispatchConvertDispatchOutputBf16NoScale(
    int rank, int numExpertPerRank, int numExpertPerToken, int maxNumInpTokenPerRank, int worldSize,
    int hiddenDim, const void* dispatchOutX, const void* dispatchOutTopkIdx,
    const void* dispTokIdToSrcTokIdMemObj, const index_t* totalRecvTokenNum, void* packedRecvX,
    int* packedRecvCount, int* packedRecvSrcInfo, uint64_t* dispTokToEpSlotMap) {
  MORI_HCU_DECLARE_WARP_INDEX_VARS;

  const int topk = numExpertPerToken;
  const int64_t maxTokensPerExpert = static_cast<int64_t>(worldSize) * maxNumInpTokenPerRank;
  const size_t hiddenBytes = static_cast<size_t>(hiddenDim) * sizeof(hip_bfloat16);

  const auto* topkIdx = reinterpret_cast<const index_t*>(dispatchOutTopkIdx);
  const auto* dispatchSrcTokenPos = reinterpret_cast<const index_t*>(dispTokIdToSrcTokIdMemObj);
  auto* packedRecvXBytes = reinterpret_cast<uint8_t*>(packedRecvX);
  const auto* dispatchOutXBytes = reinterpret_cast<const uint8_t*>(dispatchOutX);

  const int64_t totalTokens = static_cast<int64_t>(totalRecvTokenNum[0]);
  for (int i = globalWarpId; i < totalTokens * topk; i += globalWarpNum) {
    const int tokenIdx = i / topk;
    const index_t expertId = __ldg(topkIdx + i);

    const int localExpert = expertId - rank * numExpertPerRank;
    if (localExpert < 0 || localExpert >= numExpertPerRank) {
      if (laneId == 0) {
        dispTokToEpSlotMap[i] = static_cast<uint64_t>(-1);
      }
      continue;
    }

    uint32_t idx = 0;
    if (laneId == 0) {
      idx = atomicAdd(packedRecvCount + localExpert, 1u);
    }
    idx = __shfl(idx, 0);

    const uint64_t linearIndex = static_cast<uint64_t>(localExpert) * maxTokensPerExpert + idx;

    if (laneId == 0) {
      packedRecvSrcInfo[linearIndex] = dispatchSrcTokenPos[tokenIdx];
      dispTokToEpSlotMap[i] = linearIndex;
    }

    const size_t dstOffset = static_cast<size_t>(linearIndex) * hiddenBytes;
    const size_t srcOffset = static_cast<size_t>(tokenIdx) * hiddenBytes;
    core::WarpCopy<uint8_t, 7>(packedRecvXBytes + dstOffset, dispatchOutXBytes + srcOffset,
                               hiddenBytes);
  }
}

__launch_bounds__(1024, 1) __global__ void EpCombineConvertCombineInputBf16Hcu(
    int numExpertPerRank, int numExpertPerToken, int hiddenDim, const void* packedRecvX,
    const float* topkWeights, const index_t* totalRecvTokenNum, uint64_t* dispTokToEpSlotMap,
    int* packedRecvCount, mori::application::SymmMemObjPtr shmemCombineInpTokMemObj) {
  const int thdId = threadIdx.x;
  constexpr int kElemsPerVec = sizeof(int4) / sizeof(hip_bfloat16);
  const int64_t hiddenVecs = hiddenDim / kElemsPerVec;
  const int64_t hiddenBytes = static_cast<int64_t>(hiddenDim) * sizeof(hip_bfloat16);
  const auto* packedRecvXBf16 = reinterpret_cast<const hip_bfloat16*>(packedRecvX);
  auto* combineInput = shmemCombineInpTokMemObj->template GetAs<uint8_t*>();

  if (thdId < numExpertPerRank) {
    packedRecvCount[thdId] = 0;
  }

  const int64_t totalTokens = static_cast<int64_t>(totalRecvTokenNum[0]);
  for (int64_t tokenIdx = blockIdx.x; tokenIdx < totalTokens; tokenIdx += gridDim.x) {
    uint64_t slots[MAX_EXPERTS_PER_TOKEN];
    float weights[MAX_EXPERTS_PER_TOKEN];
#pragma unroll
    for (int k = 0; k < numExpertPerToken; ++k) {
      slots[k] = dispTokToEpSlotMap[tokenIdx * numExpertPerToken + k];
      weights[k] = topkWeights[tokenIdx * numExpertPerToken + k];
    }

    auto* out = combineInput + tokenIdx * hiddenBytes;
    for (int64_t vecIdx = thdId; vecIdx < hiddenVecs; vecIdx += blockDim.x) {
      float accum[kElemsPerVec] = {0.0f};

#pragma unroll
      for (int k = 0; k < numExpertPerToken; ++k) {
        if (slots[k] != static_cast<uint64_t>(-1)) {
          const auto* srcRow = packedRecvXBf16 + slots[k] * hiddenDim;
          const int4 srcVec = reinterpret_cast<const int4*>(srcRow)[vecIdx];
          const auto* srcElems = reinterpret_cast<const hip_bfloat16*>(&srcVec);
#pragma unroll
          for (int e = 0; e < kElemsPerVec; ++e) {
            accum[e] += static_cast<float>(srcElems[e]) * weights[k];
          }
        }
      }

      int4 outVec;
      auto* outElems = reinterpret_cast<hip_bfloat16*>(&outVec);
#pragma unroll
      for (int e = 0; e < kElemsPerVec; ++e) {
        outElems[e] = static_cast<hip_bfloat16>(accum[e]);
      }
      reinterpret_cast<int4*>(out)[vecIdx] = outVec;
    }
  }
}

__launch_bounds__(1024, 1) __global__
    void EpCombineSyncBarrierBf16Hcu(int rank, int gpuPerNode, uint64_t* crossDeviceBarrierFlag,
                                     mori::application::SymmMemObjPtr crossDeviceBarrierMemObj) {
  const int laneId = threadIdx.x & (warpSize - 1);
  const int myNode = rank / gpuPerNode;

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
    while (core::AtomicLoadRelaxedSystem(localBarrierPtr + destPe) != barrierFlag) {
    }
  }
}

__forceinline__ __device__ void CombineIntraNodeLLBf16Hcu(
    int rank, int worldSize, int gpuPerNode, int hiddenDim, int maxNumInpTokenPerRank,
    int numExpertPerToken, int rdmaBlockNum, int curRankNumToken, index_t* dispDestTokIdMap,
    mori::application::SymmMemObjPtr shmemCombineInpTokMemObj,
    mori::application::SymmMemObjPtr shmemStagingTokMemObj) {
  constexpr size_t hiddenTypeSize = sizeof(hip_bfloat16);
  const int thdId = threadIdx.x;
  const int laneId = threadIdx.x & (warpSize - 1);
  const int warpId = thdId / warpSize;
  const int warpNum = blockDim.x / warpSize;
  const int blockNum = gridDim.x;
  const int globalWarpId = blockIdx.x * warpNum + warpId;
  const int myNode = rank / gpuPerNode;
  const int nNodes = worldSize / gpuPerNode;
  const int maxNumTokensToRecvPerRank = maxNumInpTokenPerRank;
  const int maxNumTokensToRecv = worldSize * maxNumTokensToRecvPerRank;
  const size_t hiddenBytes = static_cast<size_t>(hiddenDim) * hiddenTypeSize;

  if (curRankNumToken == 0) return;

  const int blockOffset = rdmaBlockNum;
  const int xgmiBlockNum = blockNum - rdmaBlockNum;
  const int xgmiWarpNum = xgmiBlockNum * warpNum;

  extern __shared__ char sharedMem[];
  auto** srcPtrs = reinterpret_cast<hip_bfloat16**>(sharedMem) + warpId * numExpertPerToken;
  auto* stagingPtr = shmemStagingTokMemObj->template GetAs<uint8_t*>() +
                     static_cast<size_t>(nNodes + myNode) * maxNumTokensToRecvPerRank * hiddenBytes;

  const int warpsPerToken = (xgmiWarpNum + curRankNumToken - 1) / curRankNumToken;
  const int hiddenDimPerWarp = (hiddenDim + warpsPerToken - 1) / warpsPerToken;

  for (int i = globalWarpId - blockOffset * warpNum; i < (curRankNumToken * warpsPerToken);
       i += xgmiWarpNum) {
    const int tokenId = i / warpsPerToken;
    const int inTokenPartId = i % warpsPerToken;
    const int hiddenDimOffset = inTokenPartId * hiddenDimPerWarp;
    const int remainingHiddenDim = hiddenDim - hiddenDimOffset;
    const int hiddenDimSize =
        remainingHiddenDim <= 0
            ? 0
            : (remainingHiddenDim < hiddenDimPerWarp ? remainingHiddenDim : hiddenDimPerWarp);

    if (laneId < numExpertPerToken) {
      srcPtrs[laneId] = nullptr;
      const index_t destTokId = dispDestTokIdMap[tokenId * numExpertPerToken + laneId];
      if (destTokId >= 0) {
        const index_t destPe = destTokId / maxNumTokensToRecv;
        const index_t destNode = destPe / gpuPerNode;
        if (destNode == myNode) {
          const index_t destLocalTokId = destTokId - destPe * maxNumTokensToRecv;
          srcPtrs[laneId] = shmemCombineInpTokMemObj->template GetAs<hip_bfloat16*>(destPe) +
                            static_cast<size_t>(destLocalTokId) * hiddenDim + hiddenDimOffset;
        }
      }
    }

    core::WarpAccum<hip_bfloat16, 4>(
        reinterpret_cast<hip_bfloat16*>(stagingPtr + static_cast<size_t>(tokenId) * hiddenBytes) +
            hiddenDimOffset,
        srcPtrs, nullptr, numExpertPerToken, hiddenDimSize);
  }
}

__forceinline__ __device__ void CombineInterNodeLLBf16Hcu(
    int rank, int worldSize, int gpuPerNode, int hiddenDim, int maxNumInpTokenPerRank,
    int numExpertPerToken, int rdmaBlockNum, int numQpPerPe, index_t* interNodeDispDestTokIdMap,
    index_t* interNodeChunkFlagCombine, uint32_t* interNodeBlocksBarrier,
    uint64_t* crossDeviceBarrierFlag, uint64_t* localChunkFlag, uint64_t* localNodeRecvTokenNum,
    mori::application::SymmMemObjPtr shmemCombineInpTokMemObj,
    mori::application::SymmMemObjPtr shmemStagingTokMemObj,
    mori::application::SymmMemObjPtr crossDeviceBarrierMemObj) {
  constexpr size_t hiddenTypeSize = sizeof(hip_bfloat16);
  const int thdId = threadIdx.x;
  const int laneId = threadIdx.x & (warpSize - 1);
  const int warpId = thdId / warpSize;
  const int warpNum = blockDim.x / warpSize;
  const int globalWarpId = blockIdx.x * warpNum + warpId;
  const int myNode = rank / gpuPerNode;
  const int nNodes = worldSize / gpuPerNode;
  const int maxNumTokensToRecvPerRank = maxNumInpTokenPerRank;
  const int maxNumTokensToRecv = worldSize * maxNumTokensToRecvPerRank;
  const int maxChunkNum = core::CeilDiv(maxNumInpTokenPerRank, warpSize);
  const size_t hiddenBytes = static_cast<size_t>(hiddenDim) * hiddenTypeSize;

  uint64_t* chunkFlag = localChunkFlag;
  uint64_t* nodeRecvTokenNum = localNodeRecvTokenNum;

  extern __shared__ char sharedMem[];
  auto** srcPtrs = reinterpret_cast<hip_bfloat16**>(sharedMem) + warpId * numExpertPerToken;
  auto* stagingPtr = shmemStagingTokMemObj->template GetAs<uint8_t*>();

  const int rdmaWarpNum = rdmaBlockNum * warpNum;
  for (int n = 0; n < (nNodes - 1); n++) {
    const int node = (myNode + n + 1) % nNodes;
    uint64_t nodeCount = nodeRecvTokenNum[node];
    if (nodeCount > 0) nodeCount -= 1;
    if (nodeCount == 0) continue;

    constexpr int warpsPerToken = 4;
    const int hiddenDimPerWarp = (hiddenDim + warpsPerToken - 1) / warpsPerToken;

    for (int i = globalWarpId; i < (nodeCount * warpsPerToken); i += rdmaWarpNum) {
      const int tokenId = i / warpsPerToken;
      const int k = tokenId / warpSize;
      const int startTokenIdx = k * warpSize;
      uint64_t thisChunkTokenNum = chunkFlag[node * maxChunkNum + k];
      thisChunkTokenNum -= (thisChunkTokenNum > 0) ? 1 : 0;

      if ((tokenId - startTokenIdx) < thisChunkTokenNum) {
        const int inTokenPartId = i % warpsPerToken;
        const int hiddenDimOffset = inTokenPartId * hiddenDimPerWarp;
        const int remainingHiddenDim = hiddenDim - hiddenDimOffset;
        const int hiddenDimSize =
            remainingHiddenDim <= 0
                ? 0
                : (remainingHiddenDim < hiddenDimPerWarp ? remainingHiddenDim : hiddenDimPerWarp);

        const int globalTokenId = node * maxNumTokensToRecvPerRank + tokenId;
        if (laneId < numExpertPerToken) {
          srcPtrs[laneId] = nullptr;
          const index_t destTokId =
              interNodeDispDestTokIdMap[globalTokenId * numExpertPerToken + laneId];
          if (destTokId >= 0) {
            const index_t destPe = destTokId / maxNumTokensToRecv;
            const index_t destNode = destPe / gpuPerNode;
            if (destNode == myNode) {
              const index_t destLocalTokId = destTokId - destPe * maxNumTokensToRecv;
              srcPtrs[laneId] = shmemCombineInpTokMemObj->template GetAs<hip_bfloat16*>(destPe) +
                                static_cast<size_t>(destLocalTokId) * hiddenDim + hiddenDimOffset;
            }
          }
        }

        core::WarpAccum<hip_bfloat16, 4>(
            reinterpret_cast<hip_bfloat16*>(stagingPtr +
                                            static_cast<size_t>(globalTokenId) * hiddenBytes) +
                hiddenDimOffset,
            srcPtrs, nullptr, numExpertPerToken, hiddenDimSize);
      }

      index_t finished = 0;
      if (laneId == 0) {
        finished = atomicAdd(&interNodeChunkFlagCombine[node * maxChunkNum + k], 1);
      }
      finished = __shfl(finished, 0);
      if ((finished + 1) >= (warpsPerToken * warpSize)) {
        if (laneId == 0) {
          core::AtomicStoreSeqCstSystem(chunkFlag + node * maxChunkNum + k, uint64_t{0});
          core::AtomicStoreRelaxedSystem(interNodeChunkFlagCombine + node * maxChunkNum + k,
                                         index_t{0});
          const int proxyPe = node * gpuPerNode + (rank % gpuPerNode);
          const int qpId = k % numQpPerPe;
          shmem::ShmemPutUint8NbiThreadOp(
              shmemStagingTokMemObj,
              static_cast<size_t>((myNode + nNodes) * maxNumTokensToRecvPerRank + startTokenIdx) *
                  hiddenBytes,
              shmemStagingTokMemObj,
              static_cast<size_t>(node * maxNumTokensToRecvPerRank + startTokenIdx) * hiddenBytes,
              thisChunkTokenNum * hiddenBytes, proxyPe, qpId);
        }
      }
    }
  }

  __threadfence_system();

  int finishedWarp = 0;
  uint64_t barrierFlag = 0;
  if (laneId == 0) {
    finishedWarp = atomicAdd(&interNodeBlocksBarrier[0], 1);
    barrierFlag = core::AtomicLoadRelaxed(crossDeviceBarrierFlag);
  }
  finishedWarp = __shfl(finishedWarp, 0);
  barrierFlag = __shfl(barrierFlag, 0);

  if ((finishedWarp + 1) == (rdmaBlockNum * warpNum)) {
    if (laneId < nNodes) {
      core::AtomicStoreSeqCstSystem(localNodeRecvTokenNum + laneId, uint64_t{0});
    }

    for (int nodeIdx = 0; nodeIdx < nNodes; nodeIdx++) {
      if (nodeIdx == myNode) continue;
      const int proxyPe = nodeIdx * gpuPerNode + (rank % gpuPerNode);
      for (int i = 0; i < numQpPerPe; i++) {
        if (laneId == 0) {
          shmem::ShmemAtomicUint64NonFetchThreadOp(crossDeviceBarrierMemObj,
                                                   rank * sizeof(uint64_t), 1, proxyPe, i);
        }
      }
    }

    if (laneId == 0) interNodeBlocksBarrier[0] = 0;

    uint64_t* localBarrierPtr = crossDeviceBarrierMemObj->template GetAs<uint64_t*>();
    if ((laneId < nNodes) && (laneId != myNode)) {
      const int proxyPe = laneId * gpuPerNode + (rank % gpuPerNode);
      while (core::AtomicLoadRelaxedSystem(localBarrierPtr + proxyPe) !=
             (barrierFlag * numQpPerPe)) {
      }
    }
  }
}

__launch_bounds__(1024, 1) __global__ void EpCombineInterNodeV1KernelLowLatencyBf16Hcu(
    int rank, int worldSize, int gpuPerNode, int hiddenDim, int maxNumInpTokenPerRank,
    int numExpertPerToken, int rdmaBlockNum, int curRankNumToken, int numQpPerPe,
    index_t* dispDestTokIdMap, index_t* interNodeDispDestTokIdMap,
    index_t* interNodeChunkFlagCombine, uint32_t* interNodeBlocksBarrier,
    uint64_t* crossDeviceBarrierFlag, uint64_t* localChunkFlag, uint64_t* localNodeRecvTokenNum,
    mori::application::SymmMemObjPtr shmemCombineInpTokMemObj,
    mori::application::SymmMemObjPtr shmemStagingTokMemObj,
    mori::application::SymmMemObjPtr crossDeviceBarrierMemObj) {
  if (blockIdx.x < rdmaBlockNum) {
    CombineInterNodeLLBf16Hcu(
        rank, worldSize, gpuPerNode, hiddenDim, maxNumInpTokenPerRank, numExpertPerToken,
        rdmaBlockNum, numQpPerPe, interNodeDispDestTokIdMap, interNodeChunkFlagCombine,
        interNodeBlocksBarrier, crossDeviceBarrierFlag, localChunkFlag, localNodeRecvTokenNum,
        shmemCombineInpTokMemObj, shmemStagingTokMemObj, crossDeviceBarrierMemObj);
  } else {
    CombineIntraNodeLLBf16Hcu(rank, worldSize, gpuPerNode, hiddenDim, maxNumInpTokenPerRank,
                              numExpertPerToken, rdmaBlockNum, curRankNumToken, dispDestTokIdMap,
                              shmemCombineInpTokMemObj, shmemStagingTokMemObj);
  }
}

__launch_bounds__(1024, 1) __global__
    void EpCombineAllBf16Hcu(int rank, int worldSize, int gpuPerNode, int hiddenDim,
                             int maxNumInpTokenPerRank, int numExpertPerRank, int numExpertPerToken,
                             int curRankNumToken, const index_t* tokenIndices,
                             index_t* totalRecvTokenNum, index_t* blockFlagCounter,
                             index_t* interNodeDispSendMap,
                             mori::application::SymmMemObjPtr shmemStagingTokMemObj,
                             mori::application::SymmMemObjPtr shmemCombineOutTokMemObj) {
  MORI_HCU_DECLARE_WARP_INDEX_VARS;
  const int myPe = rank;
  const int myNode = myPe / gpuPerNode;
  const int nNodes = worldSize / gpuPerNode;
  const size_t hiddenBytes = static_cast<size_t>(hiddenDim) * sizeof(hip_bfloat16);
  const size_t combXferBytes = hiddenBytes;

  if (globalWarpId == 0) {
    if (laneId == 0) totalRecvTokenNum[0] = 0;
    if (laneId < nNodes) blockFlagCounter[laneId] = 0;
  }
  if (curRankNumToken == 0) return;

  extern __shared__ char sharedMem[];
  auto** srcPtrs = reinterpret_cast<hip_bfloat16**>(sharedMem) + warpId * numExpertPerToken;
  auto* stagingPtr = shmemStagingTokMemObj->template GetAs<uint8_t*>() +
                     static_cast<size_t>(nNodes) * maxNumInpTokenPerRank * combXferBytes;

  const int warpsPerToken = (globalWarpNum + curRankNumToken - 1) / curRankNumToken;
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

    int laneNode = -1;
    if (laneId < numExpertPerToken) {
      const index_t laneExpert = tokenIndices[tokenId * numExpertPerToken + laneId];
      if (laneExpert >= 0) {
        const int lanePe = laneExpert / numExpertPerRank;
        laneNode = lanePe / gpuPerNode;
      }
    }

    if (laneId < nNodes) {
      srcPtrs[laneId] = nullptr;
    }

    for (int n = 0; n < nNodes; ++n) {
      if (__any(laneNode == n) && (laneId == 0)) {
        const int mappedId = (n == myNode) ? tokenId : interNodeDispSendMap[nNodes * tokenId + n];
        uint8_t* base =
            stagingPtr + static_cast<size_t>(n * maxNumInpTokenPerRank + mappedId) * combXferBytes;
        srcPtrs[n] = reinterpret_cast<hip_bfloat16*>(base) + hiddenDimOffset;
      }
    }

    core::WarpAccum<hip_bfloat16, 4>(shmemCombineOutTokMemObj->template GetAs<hip_bfloat16*>() +
                                         static_cast<size_t>(tokenId) * hiddenDim + hiddenDimOffset,
                                     srcPtrs, nullptr, nNodes, hiddenDimSize);
  }
}

void LaunchDispatch(ChunkedSyncBf16Args args, dim3 grid, dim3 block, hipStream_t stream) {
  EpDispatchCopyToStagingBf16Hcu<<<grid, block, 65536, stream>>>(
      args.config.rank, args.config.numExpertPerToken, args.config.maxNumInpTokenPerRank,
      args.curRankNumToken, args.config.hiddenDim, args.inpTokenBuf, args.tokenIndices,
      args.weightsBuf, args.shmemStagingTokMemObj->localPtr);

  EpDispatchInterNodeV1KernelLowLatencyBf16Hcu<<<grid, block, 20000, stream>>>(
      args.config.rank, args.config.worldSize, args.config.gpuPerNode, args.config.hiddenDim,
      args.config.maxNumInpTokenPerRank, args.config.numExpertPerRank,
      args.config.numExpertPerToken, args.rdmaBlockNum, args.curRankNumToken,
      args.config.numQpPerPe, args.tokenIndices, args.inpTokenBuf, args.weightsBuf,
      args.dispatchGridBarrier, args.combineGridBarrier, args.destPeTokenCounter,
      args.dispDestTokIdMap, args.totalRecvTokenNum, args.crossDeviceBarrierFlag,
      args.blockFlagCounter, args.interNodeBlocksBarrier, args.interNodeDispDestTokIdMap,
      args.interNodeDispSendMap, args.shmemDispatchInpTokMemObj, args.shmemStagingTokMemObj,
      args.shmemDispatchOutTokMemObj, args.shmemDispatchOutWeightsMemObj,
      args.shmemOutIndicesMemObj, args.recvTokenNumMemObj, args.dispTokOffsetMemObj,
      args.dispTokIdToSrcTokIdMemObj, args.interNodeChunkFlagMemObj, args.nodeRecvTokenNumMemObj);

  const auto* dispatchOutX =
      args.shmemDispatchOutTokMemObj->template GetAs<uint8_t*>(args.config.rank);
  const auto* dispatchOutTopkIdx =
      args.shmemOutIndicesMemObj->template GetAs<index_t*>(args.config.rank);
  const auto* dispatchSrcTokenPos =
      args.dispTokIdToSrcTokIdMemObj->template GetAs<index_t*>(args.config.rank);
  EpDispatchConvertDispatchOutputBf16NoScale<<<grid, block, 65536, stream>>>(
      args.config.rank, args.config.numExpertPerRank, args.config.numExpertPerToken,
      args.config.maxNumInpTokenPerRank, args.config.worldSize, args.config.hiddenDim, dispatchOutX,
      dispatchOutTopkIdx, dispatchSrcTokenPos, args.totalRecvTokenNum, args.standardPackedRecvX,
      args.standardPackedRecvCount, args.standardPackedRecvSrcInfo, args.dispTokToEpSlotMap);
}

void LaunchCombine(ChunkedSyncBf16Args args, dim3 grid, dim3 block, hipStream_t stream) {
  EpCombineConvertCombineInputBf16Hcu<<<240, 512, 20000, stream>>>(
      args.config.numExpertPerRank, args.config.numExpertPerToken, args.config.hiddenDim,
      args.standardPackedRecvX,
      args.shmemDispatchOutWeightsMemObj->template GetAs<float*>(args.config.rank),
      args.totalRecvTokenNum, args.dispTokToEpSlotMap, args.standardPackedRecvCount,
      args.shmemCombineInpTokMemObj);

  EpCombineSyncBarrierBf16Hcu<<<1, 64, 0, stream>>>(args.config.rank, args.config.gpuPerNode,
                                                    args.crossDeviceBarrierFlag,
                                                    args.crossDeviceBarrierMemObj);

  EpCombineInterNodeV1KernelLowLatencyBf16Hcu<<<grid, block, 32769, stream>>>(
      args.config.rank, args.config.worldSize, args.config.gpuPerNode, args.config.hiddenDim,
      args.config.maxNumInpTokenPerRank, args.config.numExpertPerToken, args.rdmaBlockNum,
      args.curRankNumToken, args.config.numQpPerPe, args.dispDestTokIdMap,
      args.interNodeDispDestTokIdMap, args.interNodeChunkFlagCombine, args.interNodeBlocksBarrier,
      args.crossDeviceBarrierFlag, args.interNodeChunkFlagMemObj->template GetAs<uint64_t*>(),
      args.nodeRecvTokenNumMemObj->template GetAs<uint64_t*>(), args.shmemCombineInpTokMemObj,
      args.shmemStagingTokMemObj, args.crossDeviceBarrierMemObj);

  EpCombineAllBf16Hcu<<<grid, block, 65536, stream>>>(
      args.config.rank, args.config.worldSize, args.config.gpuPerNode, args.config.hiddenDim,
      args.config.maxNumInpTokenPerRank, args.config.numExpertPerRank,
      args.config.numExpertPerToken, args.curRankNumToken, args.tokenIndices,
      args.totalRecvTokenNum, args.blockFlagCounter, args.interNodeDispSendMap,
      args.shmemStagingTokMemObj, args.shmemCombineOutTokMemObj);
}

#undef MORI_HCU_DECLARE_BF16_DISPATCH_LAYOUT
#undef MORI_HCU_DECLARE_WARP_INDEX_VARS

}  // namespace chunkedSyncBf16
}  // namespace hcu
}  // namespace moe
}  // namespace mori
