// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

// Minimal SHCA device primitives for GPU-initiated RDMA writes/atomics.
#pragma once

#include <hip/hip_runtime.h>
#include <infiniband/shca_dv.h>

#include <cassert>

#include "mori/core/transport/rdma/device_primitives.hpp"
#include "mori/core/utils.hpp"

namespace mori {
namespace core {

constexpr uint32_t kShcaProviderUsePostedDoorbellValue = 1u << 0;

union ShcaSegment {
  shca_wqe_ctrl_seg ctrl;
  shca_wqe_raddr_seg raddr;
  shca_wqe_data_seg data;
  shca_wqe_inline_data_seg inl;
  shca_wqe_atomic_seg atomic;
} __attribute__((__aligned__(16)));

inline __device__ ShcaSegment* ShcaWqe(WorkQueueHandle& wq, uint32_t idx) {
  return reinterpret_cast<ShcaSegment*>(wq.sqAddr) + ((idx & (wq.sqWqeNum - 1)) * 4);
}

inline __device__ shca_wqe_data_seg* ShcaRwqe(WorkQueueHandle& wq, uint32_t idx) {
  uintptr_t rqAddr = reinterpret_cast<uintptr_t>(wq.rqAddr);
  uint32_t wqeIdx = idx & (wq.rqWqeNum - 1);
  return reinterpret_cast<shca_wqe_data_seg*>(rqAddr + wqeIdx * SHCA_RECV_WQE_BB);
}

inline __device__ uint64_t ShcaDoorbellValueFromLastWqe(WorkQueueHandle& wq) {
  uint32_t postedEnd =
      *reinterpret_cast<volatile uint32_t*>(wq.dbrRecAddr);
  ShcaSegment* seg = ShcaWqe(wq, postedEnd - 1);
  return *reinterpret_cast<volatile uint64_t*>(&seg[0].ctrl);
}

inline __device__ uint64_t ShcaPostWriteImpl(WorkQueueHandle& wq, uint32_t curPostIdx,
                                             bool cqeSignal, uint32_t qpn, uintptr_t laddr,
                                             uint64_t lkey, uintptr_t raddr, uint64_t rkey,
                                             size_t bytes) {
  ShcaSegment* seg = ShcaWqe(wq, curPostIdx);
  seg[0].ctrl = {};
  seg[0].ctrl.opcode = SHCA_OPCODE_RDMA_WRITE;
  seg[0].ctrl.wrid = curPostIdx;
  seg[0].ctrl.bf_flag = 0;
  seg[0].ctrl.qpn = qpn;
  seg[0].ctrl.ds = 3;
  seg[0].ctrl.fm_ce_se = cqeSignal ? SHCA_WQE_CTRL_CQ_ALWAYS : 0;
  seg[0].ctrl.signature = 0;
  seg[0].ctrl.imm = 0;

  seg[1].raddr = {};
  seg[1].raddr.raddr = raddr;
  seg[1].raddr.rkey = rkey;

  seg[2].data = {};
  seg[2].data.byte_count = bytes;
  seg[2].data.lkey = lkey;
  seg[2].data.addr = laddr;
  return reinterpret_cast<uint64_t*>(&seg[0].ctrl)[0];
}

template <>
inline __device__ uint64_t PostRecv<ProviderType::SHCA>(WorkQueueHandle& wq,
                                                        uint32_t curPostIdx,
                                                        bool cqeSignal, uint32_t qpn,
                                                        uintptr_t laddr, uint64_t lkey,
                                                        size_t bytes) {
  shca_wqe_data_seg* wqe = ShcaRwqe(wq, curPostIdx);
  *wqe = {};
  wqe->byte_count = bytes;
  wqe->lkey = lkey;
  wqe->addr = laddr;
  return reinterpret_cast<uint64_t*>(wqe)[0];
}

template <>
inline __device__ uint64_t PostRecv<ProviderType::SHCA>(WorkQueueHandle& wq, uint32_t qpn,
                                                        uintptr_t laddr, uint64_t lkey,
                                                        size_t bytes) {
  uint32_t curPostIdx = atomicAdd(&wq.postIdx, 1);
  return PostRecv<ProviderType::SHCA>(wq, curPostIdx, true, qpn, laddr, lkey, bytes);
}

template <>
inline __device__ uint64_t PostWrite<ProviderType::SHCA>(
    WorkQueueHandle& wq, uint32_t curPostIdx, uint32_t curMsntblSlotIdx,
    uint32_t curPsnIdx, bool cqeSignal, uint32_t qpn, uintptr_t laddr, uint64_t lkey,
    uintptr_t raddr, uint64_t rkey, size_t bytes) {
  return ShcaPostWriteImpl(wq, curPostIdx, cqeSignal, qpn, laddr, lkey, raddr, rkey, bytes);
}

template <>
inline __device__ uint64_t PostRead<ProviderType::SHCA>(
    WorkQueueHandle&, uint32_t, uint32_t, uint32_t, bool, uint32_t, uintptr_t, uint64_t,
    uintptr_t, uint64_t, size_t) {
  assert(false && "SHCA RDMA read is not implemented");
  return 0;
}

template <>
inline __device__ uint64_t PostWrite<ProviderType::SHCA>(
    WorkQueueHandle& wq, uint32_t qpn, uintptr_t laddr, uint64_t lkey, uintptr_t raddr,
    uint64_t rkey, size_t bytes) {
  uint32_t curPostIdx = atomicAdd(&wq.postIdx, 1);
  return ShcaPostWriteImpl(wq, curPostIdx, true, qpn, laddr, lkey, raddr, rkey, bytes);
}

template <>
inline __device__ uint64_t PostRead<ProviderType::SHCA>(
    WorkQueueHandle&, uint32_t, uintptr_t, uint64_t, uintptr_t, uint64_t, size_t) {
  assert(false && "SHCA RDMA read is not implemented");
  return 0;
}

template <>
inline __device__ uint64_t PostWriteInline<ProviderType::SHCA>(
    WorkQueueHandle& wq, uint32_t curPostIdx, uint32_t curMsntblSlotIdx,
    uint32_t curPsnIdx, bool cqeSignal, uint32_t qpn, void* val, uintptr_t raddr,
    uint64_t rkey, size_t bytes) {
  assert(bytes <= 8);
  ShcaSegment* seg = ShcaWqe(wq, curPostIdx);
  seg[0].ctrl = {};
  seg[0].ctrl.opcode = SHCA_OPCODE_RDMA_WRITE;
  seg[0].ctrl.wrid = curPostIdx;
  seg[0].ctrl.bf_flag = 0;
  seg[0].ctrl.qpn = qpn;
  seg[0].ctrl.ds = 3;
  seg[0].ctrl.fm_ce_se = cqeSignal ? SHCA_WQE_CTRL_CQ_ALWAYS : 0;
  seg[0].ctrl.signature = 0;
  seg[0].ctrl.imm = 0;

  seg[1].raddr = {};
  seg[1].raddr.raddr = raddr;
  seg[1].raddr.rkey = rkey;

  seg[2].inl = {};
  seg[2].inl.length = bytes;
  seg[2].inl.is_inline = SHCA_WQE_SEND_INLINE;
  uint8_t* dst = reinterpret_cast<uint8_t*>(&seg[2].inl + 1);
  uint8_t* src = reinterpret_cast<uint8_t*>(val);
  for (int i = 0; i < bytes; ++i) dst[i] = src[i];
  return reinterpret_cast<uint64_t*>(&seg[0].ctrl)[0];
}

template <>
inline __device__ uint64_t PostWriteInline<ProviderType::SHCA>(
    WorkQueueHandle& wq, uint32_t qpn, void* val, uintptr_t raddr, uint64_t rkey,
    size_t bytes) {
  uint32_t curPostIdx = atomicAdd(&wq.postIdx, 1);
  return PostWriteInline<ProviderType::SHCA>(wq, curPostIdx, curPostIdx, curPostIdx, true, qpn,
                                             val, raddr, rkey, bytes);
}

template <>
inline __device__ uint64_t PostAtomic<ProviderType::SHCA>(
    WorkQueueHandle& wq, uint32_t curPostIdx, uint32_t curMsntblSlotIdx,
    uint32_t curPsnIdx, bool cqeSignal, uint32_t qpn, uintptr_t laddr, uint64_t lkey,
    uintptr_t raddr, uint64_t rkey, void* val_1, void* val_2, uint32_t typeBytes,
    atomicType amo_op) {
  assert(typeBytes == 8);
  assert(amo_op == AMO_ADD || amo_op == AMO_FETCH_ADD);
  ShcaSegment* seg = ShcaWqe(wq, curPostIdx);
  seg[0].ctrl = {};
  seg[0].ctrl.opcode = SHCA_OPCODE_ATOMIC_FA;
  seg[0].ctrl.wrid = curPostIdx;
  seg[0].ctrl.bf_flag = 0;
  seg[0].ctrl.qpn = qpn;
  seg[0].ctrl.ds = 4;
  seg[0].ctrl.fm_ce_se = cqeSignal ? SHCA_WQE_CTRL_CQ_ALWAYS : 0;
  seg[0].ctrl.signature = 0;
  seg[0].ctrl.imm = 0;

  seg[1].raddr = {};
  seg[1].raddr.raddr = raddr;
  seg[1].raddr.rkey = rkey;

  seg[2].atomic = {};
  seg[2].atomic.swap_add = *reinterpret_cast<uint64_t*>(val_1);
  seg[2].atomic.compare = 0;

  seg[3].data = {};
  seg[3].data.byte_count = typeBytes;
  seg[3].data.lkey = lkey;
  seg[3].data.addr = laddr;
  return reinterpret_cast<uint64_t*>(&seg[0].ctrl)[0];
}

template <>
inline __device__ uint64_t PostAtomic<ProviderType::SHCA>(
    WorkQueueHandle& wq, uint32_t qpn, uintptr_t laddr, uint64_t lkey, uintptr_t raddr,
    uint64_t rkey, void* val_1, void* val_2, uint32_t typeBytes, atomicType amo_op) {
  uint32_t curPostIdx = atomicAdd(&wq.postIdx, 1);
  return PostAtomic<ProviderType::SHCA>(wq, curPostIdx, curPostIdx, curPostIdx, true, qpn,
                                        laddr, lkey, raddr, rkey, val_1, val_2, typeBytes, amo_op);
}

#define MORI_SHCA_POST_ATOMIC_TYPED(TYPE)                                                    \
  template <>                                                                                 \
  inline __device__ uint64_t PostAtomic<ProviderType::SHCA, TYPE>(                            \
      WorkQueueHandle& wq, uint32_t curPostIdx, uint32_t curMsntblSlotIdx,                    \
      uint32_t curPsnIdx, bool cqeSignal, uint32_t qpn, uintptr_t laddr, uint64_t lkey,       \
      uintptr_t raddr, uint64_t rkey, const TYPE val_1, const TYPE val_2,                     \
      atomicType amo_op) {                                                                    \
    TYPE v1 = val_1;                                                                          \
    TYPE v2 = val_2;                                                                          \
    return PostAtomic<ProviderType::SHCA>(wq, curPostIdx, curMsntblSlotIdx, curPsnIdx,        \
                                          cqeSignal, qpn, laddr, lkey, raddr, rkey, &v1, &v2, \
                                          sizeof(TYPE), amo_op);                              \
  }                                                                                            \
  template <>                                                                                 \
  inline __device__ uint64_t PostAtomic<ProviderType::SHCA, TYPE>(                            \
      WorkQueueHandle& wq, uint32_t qpn, uintptr_t laddr, uint64_t lkey, uintptr_t raddr,     \
      uint64_t rkey, const TYPE val_1, const TYPE val_2, atomicType amo_op) {                 \
    TYPE v1 = val_1;                                                                          \
    TYPE v2 = val_2;                                                                          \
    return PostAtomic<ProviderType::SHCA>(wq, qpn, laddr, lkey, raddr, rkey, &v1, &v2,        \
                                          sizeof(TYPE), amo_op);                              \
  }

MORI_SHCA_POST_ATOMIC_TYPED(uint64_t)
MORI_SHCA_POST_ATOMIC_TYPED(int64_t)
MORI_SHCA_POST_ATOMIC_TYPED(unsigned long long)
MORI_SHCA_POST_ATOMIC_TYPED(long long)

#undef MORI_SHCA_POST_ATOMIC_TYPED

template <>
inline __device__ void UpdateSendDbrRecord<ProviderType::SHCA>(void* dbrRecAddr,
                                                               uint32_t wqeIdx) {
  reinterpret_cast<uint32_t*>(dbrRecAddr)[1] = wqeIdx & 0xffff;
}

template <>
inline __device__ void UpdateRecvDbrRecord<ProviderType::SHCA>(void* dbrRecAddr,
                                                               uint32_t wqeIdx) {
  reinterpret_cast<uint32_t*>(dbrRecAddr)[0] = wqeIdx & 0xffff;
}

template <>
inline __device__ void RingDoorbell<ProviderType::SHCA>(void* dbrAddr, uint64_t dbrVal) {
  __hip_atomic_store(reinterpret_cast<uint64_t*>(dbrAddr), dbrVal, __ATOMIC_SEQ_CST,
                     __HIP_MEMORY_SCOPE_SYSTEM);
}

template <>
inline __device__ void RingDoorbell<ProviderType::SHCA>(WorkQueueHandle& wq, uint64_t dbrVal) {
  __threadfence_system();
  if (wq.gpuHdpReg != nullptr) {
    __hip_atomic_store(wq.gpuHdpReg, static_cast<uint32_t>(0x1), __ATOMIC_SEQ_CST,
                       __HIP_MEMORY_SCOPE_SYSTEM);
    volatile uint32_t hdpFlushReadback =
        __hip_atomic_load(wq.gpuHdpReg, __ATOMIC_SEQ_CST, __HIP_MEMORY_SCOPE_SYSTEM);
    (void)hdpFlushReadback;
  }
  __threadfence_system();
  if ((wq.providerFlags & kShcaProviderUsePostedDoorbellValue) == 0) {
    dbrVal = ShcaDoorbellValueFromLastWqe(wq);
  }
  __atomic_signal_fence(__ATOMIC_SEQ_CST);
  uint64_t* dbrAddr = reinterpret_cast<uint64_t*>(wq.dbrAddrShadow);
  __hip_atomic_store(dbrAddr, dbrVal, __ATOMIC_SEQ_CST, __HIP_MEMORY_SCOPE_SYSTEM);
  __threadfence_system();
  if (wq.fwbBufSize == 0x100) {
    wq.dbrAddrShadow ^= 0x100;
    wq.dbrAddr = reinterpret_cast<void*>(wq.dbrAddrShadow);
  }
}

template <>
inline __device__ void UpdateDbrAndRingDbSend<ProviderType::SHCA>(
    void* dbrRecAddr, uint32_t wqeIdx, void* dbrAddr, uint64_t dbrVal, uint32_t* lockVar) {
  AcquireLock(lockVar);
  UpdateSendDbrRecord<ProviderType::SHCA>(dbrRecAddr, wqeIdx);
  __threadfence_system();
  RingDoorbell<ProviderType::SHCA>(dbrAddr, dbrVal);
  ReleaseLock(lockVar);
}

template <>
inline __device__ void UpdateDbrAndRingDbRecv<ProviderType::SHCA>(
    void* dbrRecAddr, uint32_t wqeIdx, void* dbrAddr, uint64_t dbrVal, uint32_t* lockVar) {
  AcquireLock(lockVar);
  UpdateRecvDbrRecord<ProviderType::SHCA>(dbrRecAddr, wqeIdx);
  __threadfence_system();
  ReleaseLock(lockVar);
}

template <>
inline __device__ int PollCqOnce<ProviderType::SHCA>(void* cqAddr, uint32_t cqeNum,
                                                     uint32_t consIdx, uint32_t* wqeIdx) {
  shca_cqe64* cqe = reinterpret_cast<shca_cqe64*>(cqAddr);
  uint32_t cqeIdx = consIdx & (cqeNum - 1);
  volatile shca_cqe64* entry = &cqe[cqeIdx];
  uint8_t own_se_op = *reinterpret_cast<volatile uint8_t*>(
      const_cast<uint8_t*>(&entry->own_se_op));
  uint8_t owner_bit = (consIdx / cqeNum) & 1;
  if ((own_se_op & SHCA_CQE_OWNER_MASK) == owner_bit ||
      (own_se_op >> 4) == SHCA_CQE_INVALID) {
    return -1;
  }
  if (wqeIdx) *wqeIdx = entry->wqe_counter;
  return own_se_op >> 4;
}

template <>
inline __device__ int PollCq<ProviderType::SHCA>(void* cqAddr, uint32_t cqeNum,
                                                 uint32_t* consIdx) {
  uint32_t curConsIdx = *consIdx;
  uint32_t cqeIdx = curConsIdx & (cqeNum - 1);
  shca_cqe64* cqe = reinterpret_cast<shca_cqe64*>(cqAddr) + cqeIdx;
  int opcode = -1;
  do {
    opcode = PollCqOnce<ProviderType::SHCA>(cqAddr, cqeNum, curConsIdx, nullptr);
    asm volatile("" ::: "memory");
  } while (opcode < 0);

  uint8_t owner_bit = (curConsIdx / cqeNum) & 1;
  *reinterpret_cast<volatile uint8_t*>(&cqe->own_se_op) =
      (SHCA_CQE_INVALID << 4) | owner_bit;
  *consIdx = curConsIdx + 1;
  return opcode;
}

template <>
inline __device__ int PollCq<ProviderType::SHCA>(void* cqAddr, uint32_t cqeNum,
                                                 uint32_t* consIdx, uint32_t* wqeCounter) {
  uint32_t curConsIdx = *consIdx;
  uint32_t cqeIdx = curConsIdx & (cqeNum - 1);
  shca_cqe64* cqe = reinterpret_cast<shca_cqe64*>(cqAddr) + cqeIdx;
  int opcode = -1;
  do {
    opcode = PollCqOnce<ProviderType::SHCA>(cqAddr, cqeNum, curConsIdx, wqeCounter);
    asm volatile("" ::: "memory");
  } while (opcode < 0);

  uint8_t owner_bit = (curConsIdx / cqeNum) & 1;
  *reinterpret_cast<volatile uint8_t*>(&cqe->own_se_op) =
      (SHCA_CQE_INVALID << 4) | owner_bit;
  // *consIdx = curConsIdx + 1;
  return opcode;
}

template <>
inline __device__ int PollCq<ProviderType::SHCA>(WorkQueueHandle& wqHandle,
                                                 CompletionQueueHandle& cqHandle, void* cqAddr,
                                                 uint32_t cqeNum, uint32_t* consIdx,
                                                 uint16_t* wqeCounter) {
  uint32_t wc = 0;
  int opcode = PollCq<ProviderType::SHCA>(cqAddr, cqeNum, consIdx, &wc);
  *wqeCounter = static_cast<uint16_t>(wc);
  return opcode;
}

template <>
inline __device__ void UpdateCqDbrRecord<ProviderType::SHCA>(CompletionQueueHandle& cq,
                                                             uint32_t consIdx) {
  *reinterpret_cast<uint32_t*>(cq.dbrRecAddr) = consIdx & 0xffffff;
}

template <>
inline __device__ int PollCqAndUpdateDbr<ProviderType::SHCA>(CompletionQueueHandle& cq,
                                                             uint32_t* consIdx, uint32_t* lockVar) {
  AcquireLock(lockVar);
  int opcode = PollCq<ProviderType::SHCA>(cq.cqAddr, cq.cqeNum, consIdx);
  if (opcode >= 0) UpdateCqDbrRecord<ProviderType::SHCA>(cq, *consIdx);
  ReleaseLock(lockVar);
  return opcode;
}

}  // namespace core
}  // namespace mori
