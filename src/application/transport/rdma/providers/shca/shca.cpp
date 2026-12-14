// Copyright © Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT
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
#include "mori/application/transport/rdma/providers/shca/shca.hpp"

#include <hip/hip_runtime_api.h>

#include <algorithm>
#include <cassert>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "mori/application/transport/rdma/verbs_compat.hpp"
#include "mori/application/utils/check.hpp"
#include "mori/application/utils/math.hpp"
#include "mori/utils/mori_log.hpp"

namespace mori {
namespace application {

namespace {

constexpr uint32_t kShcaProviderUsePostedDoorbellValue = 1u << 0;
constexpr uint32_t kShcaUmemValidEnable = 1u;
constexpr uint32_t kShcaQpTypeRc = 0u;
constexpr uint32_t kShcaQpStateRst = 0u;
constexpr uint32_t kShcaRqTypeRegular = 0u;
constexpr size_t kShcaUarRegSize = 8;

bool ShcaDebugEnabled() {
  const char* env = std::getenv("MORI_SHCA_DEBUG");
  return env != nullptr && std::strcmp(env, "0") != 0;
}

// Keep the existing device-finegrained allocation by default. The host-mapped
// mode is an A/B diagnostic for QP WQE backing memory: DEVX registers the host
// allocation while GPU kernels use its mapped device address. RQ and SQ share
// this allocation because SHCA DEVX exposes one QP UMEM for both queues.
bool UseHostMappedQueueMemory() {
  const char* mode = std::getenv("MORI_SHCA_QUEUE_MEM_MODE");
  if (mode == nullptr || std::strcmp(mode, "finegrained") == 0 ||
      std::strcmp(mode, "device_finegrained") == 0) {
    return false;
  }
  if (std::strcmp(mode, "host") == 0 || std::strcmp(mode, "host_mapped") == 0) {
    return true;
  }

  std::fprintf(stderr,
               "Invalid MORI_SHCA_QUEUE_MEM_MODE=%s; expected finegrained or host\\n", mode);
  std::abort();
}

const char* QueueMemoryModeName(bool hostMapped) {
  return hostMapped ? "host_mapped_coherent" : "device_finegrained";
}

uint32_t ShcaLog2Or0(uint32_t value) {
  return value == 0 ? 0 : static_cast<uint32_t>(std::ceil(std::log2(static_cast<double>(value))));
}

bool IsInfiniBandPort(const ibv_port_attr& portAttr) {
  return portAttr.link_layer == IBV_LINK_LAYER_INFINIBAND;
}

}  // namespace

/* ---------------------------------------------------------------------------------------------- */
/*                                           ShcaCqContainer                                      */
/* ---------------------------------------------------------------------------------------------- */
ShcaCqContainer::ShcaCqContainer(ibv_context* inContext, const RdmaEndpointConfig& inConfig)
    : context(inContext), config(inConfig) {
  cqeNum = RoundUpPowOfTwo(config.maxCqeNum);
  cqSize = RoundUpPowOfTwo(GetShcaCqeSize() * cqeNum);
  cqSize = (cqSize + config.alignment - 1) / config.alignment * config.alignment;

  if (config.onGpu) {
    // HIP_RUNTIME_CHECK(hipMalloc(&cqUmemAddr, cqSize));
    HIP_RUNTIME_CHECK(hipExtMallocWithFlags((void**)&cqUmemAddr, cqSize, hipDeviceMallocFinegrained));
    HIP_RUNTIME_CHECK(hipMemset(cqUmemAddr, 0, cqSize));
  } else {
    int status = posix_memalign(&cqUmemAddr, config.alignment, cqSize);
    assert(status == 0);
    std::memset(cqUmemAddr, 0, cqSize);
  }
  cqUmem = shcadv_devx_umem_reg(context, cqUmemAddr, cqSize, IBV_ACCESS_LOCAL_WRITE);
  assert(cqUmem);

  if (config.onGpu) {
    // HIP_RUNTIME_CHECK(hipMalloc(&cqDbrUmemAddr, GetShcaDbrSize()));
    HIP_RUNTIME_CHECK(hipExtMallocWithFlags((void**)&cqDbrUmemAddr,  GetShcaDbrSize(), hipDeviceMallocFinegrained));
    HIP_RUNTIME_CHECK(hipMemset(cqDbrUmemAddr, 0, GetShcaDbrSize()));
  } else {
    int status = posix_memalign(&cqDbrUmemAddr, GetShcaDbrSize(), GetShcaDbrSize());
    assert(status == 0);
    std::memset(cqDbrUmemAddr, 0, GetShcaDbrSize());
  }
  cqDbrUmem =
      shcadv_devx_umem_reg(context, cqDbrUmemAddr, GetShcaDbrSize(), IBV_ACCESS_LOCAL_WRITE);
  assert(cqDbrUmem);

  shca_devx_create_cq_in_cmd cmdIn{};
  shca_devx_create_cq_out_cmd cmdOut{};
  uint32_t eqn = 0;
  int status = shcadv_devx_query_eqn(context, 0, 0, &eqn);
  assert(status == 0);
  // Allocate user access region
  uar = shcadv_devx_alloc_uar(context, SHCADV_UAR_ALLOC_TYPE_NC);
  assert(uar);
  // Initialize CQ alignment.
  cmdIn.hdr.devx_opcode = SHCA_DEVX_OP_CREATE_CQ;
  cmdIn.req.umem_valid = kShcaUmemValidEnable;
  cmdIn.req.umem_id = cqUmem->umem_id;
  cmdIn.req.umem_off = 0;

  cmdIn.req.dbr_umem_valid = kShcaUmemValidEnable;
  cmdIn.req.dbr_umem_id = cqDbrUmem->umem_id;
  cmdIn.req.dbr_umem_off = 0;
  // Continue initializing the aligned CQ context.
  cmdIn.scqc.status = DRV_CQ_STATUS_OK;
  cmdIn.scqc.log_cq_size = ShcaLog2Or0(cqeNum);
  cmdIn.scqc.log_dbr_size = ShcaLog2Or0(cqeNum / 2);
  cmdIn.scqc.c_eqn = eqn;
  cmdIn.scqc.oi = 0;
  cmdIn.scqc.empty_ignore = 1;

  cq = shca_dv_devx_obj_create(context, &cmdIn, sizeof(cmdIn), &cmdOut, sizeof(cmdOut));
  assert(cq && cmdOut.hdr.status == 0);
  cqn = cmdOut.hdr.obj_id;

  MORI_APP_TRACE("SHCA DEVX CQ created: cqn={} cqeNum={} cqSize={} cqAddr=0x{:x}", cqn, cqeNum,
                 cqSize, reinterpret_cast<uintptr_t>(cqUmemAddr));
}

ShcaCqContainer::~ShcaCqContainer() { DestroyCompletionQueue(); }

void ShcaCqContainer::DestroyCompletionQueue() {
  if (cq) {
    shca_dv_devx_obj_destroy(cq);
    cq = nullptr;
  }
  if (uar) {
    shcadv_devx_free_uar(uar);
    uar = nullptr;
  }
  if (cqDbrUmem) {
    shcadv_devx_umem_dereg(cqDbrUmem);
    cqDbrUmem = nullptr;
  }
  if (cqDbrUmemAddr) {
    if (config.onGpu) {
      HIP_RUNTIME_CHECK(hipFree(cqDbrUmemAddr));
    } else {
      free(cqDbrUmemAddr);
    }
  }
  cqDbrUmemAddr = nullptr;
  if (cqUmem) {
    shcadv_devx_umem_dereg(cqUmem);
    cqUmem = nullptr;
  }
  if (cqUmemAddr) {
    if (config.onGpu) {
      HIP_RUNTIME_CHECK(hipFree(cqUmemAddr));
    } else {
      free(cqUmemAddr);
    }
  }
  cqUmemAddr = nullptr;
}

/* ---------------------------------------------------------------------------------------------- */
/*                                           ShcaQpContainer                                      */
/* ---------------------------------------------------------------------------------------------- */
ShcaQpContainer::ShcaQpContainer(ibv_context* inContext, const RdmaEndpointConfig& inConfig,
                                 uint32_t cqn, uint32_t pdn,
                                 ShcaDeviceContext* inDeviceContext)
    : context(inContext), deviceContext(inDeviceContext), config(inConfig) {
  hostMappedQueueMemory = config.onGpu && UseHostMappedQueueMemory();
  ComputeQueueAttrs();
  CreateQueuePair(cqn, pdn);
}

ShcaQpContainer::~ShcaQpContainer() { DestroyQueuePair(); }

void ShcaQpContainer::ComputeQueueAttrs() {
  // Receive queue attributes
  rqAttrs.wqeSize = GetShcaRqWqeSize();
  uint32_t rqMaxWr = config.maxRecvWr != 0 ? config.maxRecvWr : config.maxMsgsNum;
  uint32_t maxMsgsNum = RoundUpPowOfTwo(config.maxMsgsNum);
  uint32_t rqMaxWrRounded = RoundUpPowOfTwo(rqMaxWr);
  rqAttrs.wqSize =
      std::max(rqAttrs.wqeSize * rqMaxWrRounded, static_cast<uint32_t>(SHCA_RECV_WQE_BB));
  rqAttrs.wqeNum = rqAttrs.wqSize / rqAttrs.wqeSize;
  rqAttrs.wqeShift = ShcaLog2Or0(rqAttrs.wqeSize);
  rqAttrs.offset = 0;

  // Send queue attributes
  sqAttrs.offset = rqAttrs.wqSize;
  sqAttrs.wqeSize = GetShcaSqWqeSize();
  sqAttrs.wqSize = sqAttrs.wqeSize * maxMsgsNum;
  sqAttrs.wqeNum = sqAttrs.wqSize / SHCA_SEND_WQE_BB;
  sqAttrs.wqeShift = SHCA_SEND_WQE_SHIFT;

  // Queue pair attributes
  qpTotalSize = RoundUpPowOfTwo(rqAttrs.wqSize + sqAttrs.wqSize);
  qpTotalSize = (qpTotalSize + config.alignment - 1) / config.alignment * config.alignment;

  MORI_APP_TRACE(
      "SHCA Queue attributes computed - RQ: wqeSize={}, wqSize={}, wqeNum={}, offset={} | SQ: "
      "wqeSize={}, wqSize={}, wqeNum={}, offset={} | Total: {}",
      rqAttrs.wqeSize, rqAttrs.wqSize, rqAttrs.wqeNum, rqAttrs.offset, sqAttrs.wqeSize,
      sqAttrs.wqSize, sqAttrs.wqeNum, sqAttrs.offset, qpTotalSize);
}

void ShcaQpContainer::CreateQueuePair(uint32_t cqn, uint32_t pdn) {
  shca_devx_create_qp_in_cmd cmdIn{};
  shca_devx_create_qp_out_cmd cmdOut{};

  // Allocate user memory for QP
  if (config.onGpu && hostMappedQueueMemory) {
    HIP_RUNTIME_CHECK(hipHostMalloc(&qpUmemRegAddr, qpTotalSize,
                                    hipHostMallocMapped | hipHostMallocCoherent));
    HIP_RUNTIME_CHECK(hipHostGetDevicePointer(&qpUmemAddr, qpUmemRegAddr, 0));
    std::memset(qpUmemRegAddr, 0, qpTotalSize);
  } else if (config.onGpu) {
    HIP_RUNTIME_CHECK(
        hipExtMallocWithFlags(&qpUmemAddr, qpTotalSize, hipDeviceMallocFinegrained));
    qpUmemRegAddr = qpUmemAddr;
    HIP_RUNTIME_CHECK(hipMemset(qpUmemAddr, 0, qpTotalSize));
  } else {
    int status = posix_memalign(&qpUmemAddr, config.alignment, qpTotalSize);
    assert(status == 0);
    qpUmemRegAddr = qpUmemAddr;
    std::memset(qpUmemAddr, 0, qpTotalSize);
  }
  qpUmem =
      shcadv_devx_umem_reg(context, qpUmemRegAddr, qpTotalSize, IBV_ACCESS_LOCAL_WRITE);
  assert(qpUmem);

  // Allocate user memory for DBR
  if (config.onGpu) {
    // HIP_RUNTIME_CHECK(hipMalloc(&qpDbrUmemAddr, GetShcaDbrSize()));
    HIP_RUNTIME_CHECK(hipExtMallocWithFlags((void**)&qpDbrUmemAddr, 8, hipDeviceMallocFinegrained));
    HIP_RUNTIME_CHECK(hipMemset(qpDbrUmemAddr, 0, GetShcaDbrSize()));
  } else {
    int status = posix_memalign(&qpDbrUmemAddr, GetShcaDbrSize(), GetShcaDbrSize());
    assert(status == 0);
    std::memset(qpDbrUmemAddr, 0, GetShcaDbrSize());
  }
  qpDbrUmem =
      shcadv_devx_umem_reg(context, qpDbrUmemAddr, GetShcaDbrSize(), IBV_ACCESS_LOCAL_WRITE);
  assert(qpDbrUmem);

  // Allocate and register atomic internal buffer (ibuf)
  atomicIbufSize = (RoundUpPowOfTwo(config.atomicIbufSlots) + 1) * ATOMIC_IBUF_SLOT_SIZE;
  if (config.onGpu) {
    // HIP_RUNTIME_CHECK(hipMalloc(&atomicIbufAddr, atomicIbufSize));
    HIP_RUNTIME_CHECK(hipExtMallocWithFlags(&atomicIbufAddr, atomicIbufSize, hipDeviceMallocFinegrained));
    HIP_RUNTIME_CHECK(hipMemset(atomicIbufAddr, 0, atomicIbufSize));
  } else {
    int status = posix_memalign(&atomicIbufAddr, config.alignment, atomicIbufSize);
    assert(status == 0);
    std::memset(atomicIbufAddr, 0, atomicIbufSize);
  }
  // Register atomic ibuf as independent memory region
  int atomicIbufAccessFlag =
      MaybeAddRelaxedOrderingFlag(IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE |
                                  IBV_ACCESS_REMOTE_READ | IBV_ACCESS_REMOTE_ATOMIC);
  atomicIbufMr =
      ibv_reg_mr(deviceContext->GetIbvPd(), atomicIbufAddr, atomicIbufSize, atomicIbufAccessFlag);
  assert(atomicIbufMr);

  // Allocate user access region. This is used as a DB/BF register.
  qpUar = shcadv_devx_alloc_uar(context, SHCADV_UAR_ALLOC_TYPE_NC);
  assert(qpUar);
  assert(qpUar->reg_addr);
  if (config.onGpu) {

    uint32_t flag = hipHostRegisterPortable | hipHostRegisterMapped ;
    HIP_RUNTIME_CHECK(hipHostRegister(qpUar->reg_addr, kShcaUarRegSize, flag));
    qpUarMapped = true;
    HIP_RUNTIME_CHECK(hipHostGetDevicePointer(&qpUarPtr, qpUar->reg_addr, 0));
  } else {
    qpUarPtr = qpUar->reg_addr;
  }

  cmdIn.hdr.devx_opcode = SHCA_DEVX_OP_CREATE_QP;
  cmdIn.req.umem_valid = kShcaUmemValidEnable;
  cmdIn.req.umem_id = qpUmem->umem_id;
  cmdIn.req.umem_off = 0;
  cmdIn.req.dbr_umem_valid = kShcaUmemValidEnable;
  cmdIn.req.dbr_umem_id = qpDbrUmem->umem_id;
  cmdIn.req.dbr_umem_off = 0;

  cmdIn.qpc.qp_type = kShcaQpTypeRc;
  cmdIn.qpc.qp_state = kShcaQpStateRst;
  cmdIn.qpc.pd = pdn;
  // dushmem uses SRQ; MORI keeps a per-QP regular RQ to match the mlx5 endpoint model.
  cmdIn.qpc.rq_type = kShcaRqTypeRegular;
  cmdIn.qpc.srqn = 0xffffff;
  cmdIn.qpc.cqn_snd = cqn;
  cmdIn.qpc.cqn_rcv = cqn;
  cmdIn.qpc.log_sq_size = ShcaLog2Or0(sqAttrs.wqeNum);
  cmdIn.qpc.log_rq_size = ShcaLog2Or0(rqAttrs.wqeNum);
  cmdIn.qpc.log_rq_stride = rqAttrs.wqeShift - 4;

  qp = shca_dv_devx_obj_create(context, &cmdIn, sizeof(cmdIn), &cmdOut, sizeof(cmdOut));
  assert(qp && cmdOut.hdr.status == 0);
  qpn = cmdOut.hdr.obj_id;

  MORI_APP_TRACE(
      "SHCA DEVX QP created: qpn={} sqWqeNum={} rqWqeNum={} qpSize={} sqAddr=0x{:x} "
      "rqAddr=0x{:x} queueMemMode={}",
      qpn, sqAttrs.wqeNum, rqAttrs.wqeNum, qpTotalSize,
      reinterpret_cast<uintptr_t>(GetSqAddress()), reinterpret_cast<uintptr_t>(GetRqAddress()),
      QueueMemoryModeName(hostMappedQueueMemory));
}

void ShcaQpContainer::DestroyQueuePair() {
  if (qp) {
    shca_dv_devx_obj_destroy(qp);
    qp = nullptr;
  }
  if (qpUar) {
    if (qpUarMapped) {
      hipPointerAttribute_t attr{};
      // Multiple QPs may share the same UAR register address.
      if (hipPointerGetAttributes(&attr, qpUar->reg_addr) == hipSuccess &&
          attr.type == hipMemoryTypeHost && attr.hostPointer != nullptr) {
        HIP_RUNTIME_CHECK(hipHostUnregister(qpUar->reg_addr));
      }
      qpUarMapped = false;
    }
    shcadv_devx_free_uar(qpUar);
    qpUar = nullptr;
  }
  if (atomicIbufMr) {
    ibv_dereg_mr(atomicIbufMr);
    atomicIbufMr = nullptr;
  }
  if (atomicIbufAddr) {
    if (config.onGpu) {
      HIP_RUNTIME_CHECK(hipFree(atomicIbufAddr));
    } else {
      free(atomicIbufAddr);
    }
  }
  atomicIbufAddr = nullptr;
  if (qpDbrUmem) {
    shcadv_devx_umem_dereg(qpDbrUmem);
    qpDbrUmem = nullptr;
  }
  if (qpDbrUmemAddr) {
    if (config.onGpu) {
      HIP_RUNTIME_CHECK(hipFree(qpDbrUmemAddr));
    } else {
      free(qpDbrUmemAddr);
    }
  }
  qpDbrUmemAddr = nullptr;
  if (qpUmem) {
    shcadv_devx_umem_dereg(qpUmem);
    qpUmem = nullptr;
  }
  if (qpUmemRegAddr) {
    if (config.onGpu) {
      if (hostMappedQueueMemory) {
        HIP_RUNTIME_CHECK(hipHostFree(qpUmemRegAddr));
      } else {
        HIP_RUNTIME_CHECK(hipFree(qpUmemRegAddr));
      }
    } else {
      free(qpUmemRegAddr);
    }
  }
  qpUmemAddr = nullptr;
  qpUmemRegAddr = nullptr;
}

void ShcaQpContainer::ModifyRst2Init() {
  shca_devx_modify_qp_in_cmd cmdIn{};
  shca_devx_modify_qp_out_cmd cmdOut{};
  MORI_APP_TRACE("SHCA QP RST->INIT: qpn={}, port={}", qpn, config.portId);

  cmdIn.hdr.devx_opcode = SHCA_DEVX_OP_MODIFY_QP;
  cmdIn.hdr.obj_type = SHCA_DEVX_QP;
  cmdIn.hdr.obj_id = qpn;

  cmdIn.modify_op = SHCA_DEVX_OP_MODIFY_RST2INIT_QP;
  cmdIn.devx_attr_mask |= SHCA_DEVX_IB_QP_PORT;
  cmdIn.qpc.lport_num = config.portId;
  cmdIn.devx_attr_mask |= SHCA_DEVX_IB_QP_PKEY_INDEX;
  cmdIn.qpc.pkey_index = 0;

  int status = shca_dv_devx_obj_modify(qp, &cmdIn, sizeof(cmdIn), &cmdOut, sizeof(cmdOut));
  assert(status == 0 && cmdOut.hdr.status == 0);
}

void ShcaQpContainer::ModifyInit2Rtr(const RdmaEndpointHandle& localHandle,
                                     const RdmaEndpointHandle& remoteHandle,
                                     const ibv_port_attr& portAttr) {
  shca_devx_modify_qp_in_cmd cmdIn{};
  shca_devx_modify_qp_out_cmd cmdOut{};
  MORI_APP_TRACE("SHCA QP INIT->RTR: qpn={}, remote_qpn={}, port={}", qpn, remoteHandle.qpn,
                 localHandle.portId);

  cmdIn.hdr.devx_opcode = SHCA_DEVX_OP_MODIFY_QP;
  cmdIn.hdr.obj_type = SHCA_DEVX_QP;
  cmdIn.hdr.obj_id = qpn;
  cmdIn.modify_op = SHCA_DEVX_OP_MODIFY_INIT2RTR_QP;

  cmdIn.devx_attr_mask |= SHCA_DEVX_IB_QP_PATH_MTU;
  cmdIn.qpc.PMTU = portAttr.active_mtu;
  cmdIn.devx_attr_mask |= SHCA_DEVX_IB_QP_DEST_QPN;
  cmdIn.qpc.remote_qpn = remoteHandle.qpn;
  cmdIn.devx_attr_mask |= SHCA_DEVX_IB_QP_MIN_RNR_TIMER;
  cmdIn.qpc.min_rnr_nak = 12;
  cmdIn.devx_attr_mask |= SHCA_DEVX_IB_QP_MAX_DEST_RD_ATOMIC;
  cmdIn.qpc.log_rra_max =
      ShcaLog2Or0(deviceContext->GetRdmaDevice()->GetDeviceAttr()->orig_attr.max_qp_rd_atom + 1);
  cmdIn.devx_attr_mask |= SHCA_DEVX_IB_QP_AV;
  cmdIn.qpc.mlid = 0;
  cmdIn.qpc.sl = ReadRdmaServiceLevelEnv().value_or(0);

  assert(IsInfiniBandPort(portAttr) && "current SHCA DEVX QPC ABI only exposes IB address fields");
  cmdIn.qpc.DLID = remoteHandle.ib.lid;

  int status = shca_dv_devx_obj_modify(qp, &cmdIn, sizeof(cmdIn), &cmdOut, sizeof(cmdOut));
  assert(status == 0 && cmdOut.hdr.status == 0);
}

void ShcaQpContainer::ModifyRtr2Rts() {
  shca_devx_modify_qp_in_cmd cmdIn{};
  shca_devx_modify_qp_out_cmd cmdOut{};
  cmdIn.hdr.devx_opcode = SHCA_DEVX_OP_MODIFY_QP;
  cmdIn.hdr.obj_type = SHCA_DEVX_QP;
  cmdIn.hdr.obj_id = qpn;
  cmdIn.modify_op = SHCA_DEVX_OP_MODIFY_RTR2RTS_QP;
  cmdIn.devx_attr_mask |= SHCA_DEVX_IB_QP_MAX_QP_RD_ATOMIC;
  cmdIn.qpc.log_sra_max =
      ShcaLog2Or0(deviceContext->GetRdmaDevice()->GetDeviceAttr()->orig_attr.max_qp_rd_atom + 1);
  cmdIn.devx_attr_mask |= SHCA_DEVX_IB_QP_SQ_PSN;
  cmdIn.qpc.send_start_psn = 0x0;
  cmdIn.devx_attr_mask |= SHCA_DEVX_IB_QP_RETRY_CNT;
  cmdIn.qpc.tmo_retry_num = 7;
  cmdIn.devx_attr_mask |= SHCA_DEVX_IB_QP_RNR_RETRY;
  cmdIn.qpc.rnr_retry_num = 7;
  cmdIn.devx_attr_mask |= SHCA_DEVX_IB_QP_TIMEOUT;
  cmdIn.qpc.ack_timeout = 20;
  cmdIn.qpc.log_rtm = 1;

  int status = shca_dv_devx_obj_modify(qp, &cmdIn, sizeof(cmdIn), &cmdOut, sizeof(cmdOut));
  assert(status == 0 && cmdOut.hdr.status == 0);
}

/* ---------------------------------------------------------------------------------------------- */
/*                                       ShcaDeviceContext                                        */
/* ---------------------------------------------------------------------------------------------- */
ShcaDeviceContext::ShcaDeviceContext(RdmaDevice* rdma_device, ibv_pd* inPd)
    : RdmaDeviceContext(rdma_device, inPd) {
  shca_dv_obj obj{};
  shca_dv_pd dvPd{};
  obj.pd.in = pd;
  obj.pd.out = &dvPd;
  int status = shca_dv_init_obj(&obj, SHCA_DV_OBJ_PD);
  assert(status == 0);
  pdn = dvPd.pdn;
}

ShcaDeviceContext::~ShcaDeviceContext() {
  qpPool.clear();
  cqPool.clear();
}

RdmaEndpoint ShcaDeviceContext::CreateRdmaEndpoint(const RdmaEndpointConfig& config) {
  assert(!config.withCompChannel && "SHCA DEVX path does not support completion channels");
  assert(config.maxMsgSge <= GetRdmaDevice()->GetDeviceAttr()->orig_attr.max_sge);

  ibv_context* context = GetIbvContext();
  ShcaCqContainer* cq = new ShcaCqContainer(context, config);
  ShcaQpContainer* qp = new ShcaQpContainer(context, config, cq->cqn, pdn, this);

  RdmaEndpoint endpoint;
  endpoint.vendorId = RdmaDeviceVendorId::Hygon;
  endpoint.handle.psn = 0;
  endpoint.handle.portId = config.portId;
  endpoint.handle.maxSge = config.maxMsgSge;
  endpoint.handle.qpn = qp->qpn;

  const ibv_port_attr* portAttr = GetRdmaDevice()->GetPortAttr(config.portId);
  assert(portAttr);
  assert(portAttr->link_layer == IBV_LINK_LAYER_INFINIBAND &&
         "current SHCA DEVX path only supports InfiniBand");
  endpoint.handle.ib.lid = VerbsLidToUint32(portAttr->lid);

  endpoint.wqHandle.sqAddr = qp->GetSqAddress();
  endpoint.wqHandle.rqAddr = qp->GetRqAddress();
  endpoint.wqHandle.sqWqeNum = qp->sqAttrs.wqeNum;
  endpoint.wqHandle.rqWqeNum = qp->rqAttrs.wqeNum;
  endpoint.wqHandle.dbrRecAddr =
      static_cast<void*>(static_cast<char*>(qp->qpDbrUmemAddr));
  endpoint.wqHandle.rqdbrAddr = qp->qpDbrUmemAddr;
  endpoint.wqHandle.dbrAddr = qp->qpUarPtr;
  endpoint.wqHandle.dbrAddrShadow = reinterpret_cast<uint64_t>(qp->qpUarPtr);
  endpoint.wqHandle.fwbBufSize = kShcaUarRegSize;

  const char* hdpDisableFlushEnv = std::getenv("MORI_DISABLE_HDP_FLUSH");
  if (hdpDisableFlushEnv == nullptr || std::strcmp(hdpDisableFlushEnv, "1") != 0) {
    int hipDevId = -1;
    HIP_RUNTIME_CHECK(hipGetDevice(&hipDevId));
    HIP_RUNTIME_CHECK(hipDeviceGetAttribute(
        reinterpret_cast<int*>(&endpoint.wqHandle.gpuHdpReg), hipDeviceAttributeHdpMemFlushCntl,
        hipDevId));
  }
  if (const char* env = std::getenv("MORI_SHCA_DOORBELL_MODE")) {
    if (std::strcmp(env, "posted") == 0 || std::strcmp(env, "1") == 0) {
      endpoint.wqHandle.providerFlags |= kShcaProviderUsePostedDoorbellValue;
    }
  }

  endpoint.cqHandle.cqAddr = cq->cqUmemAddr;
  endpoint.cqHandle.dbrRecAddr = cq->cqDbrUmemAddr;
  endpoint.cqHandle.consIdx = 0;
  endpoint.cqHandle.cqeNum = cq->cqeNum;
  endpoint.cqHandle.cqeSize = GetShcaCqeSize();

  endpoint.atomicIbuf.addr = reinterpret_cast<uintptr_t>(qp->atomicIbufAddr);
  endpoint.atomicIbuf.lkey = qp->atomicIbufMr->lkey;
  endpoint.atomicIbuf.rkey = qp->atomicIbufMr->rkey;
  endpoint.atomicIbuf.nslots = RoundUpPowOfTwo(config.atomicIbufSlots);

  cqPool.insert({cq->cqn, std::move(std::unique_ptr<ShcaCqContainer>(cq))});
  qpPool.insert({qp->qpn, std::move(std::unique_ptr<ShcaQpContainer>(qp))});

  if (ShcaDebugEnabled()) {
    MORI_APP_INFO(
        "SHCA DEVX endpoint qpn={} cqn={} sq={} sqWqeNum={} rq={} rqWqeNum={} qp.dbrec={} "
        "uar={} cq={} cq.dbrec={} atomicIbuf={} lkey={} rkey={}",
        qp->qpn, cq->cqn, endpoint.wqHandle.sqAddr, endpoint.wqHandle.sqWqeNum,
        endpoint.wqHandle.rqAddr, endpoint.wqHandle.rqWqeNum, endpoint.wqHandle.dbrRecAddr,
        endpoint.wqHandle.dbrAddr, endpoint.cqHandle.cqAddr, endpoint.cqHandle.dbrRecAddr,
        reinterpret_cast<void*>(endpoint.atomicIbuf.addr), endpoint.atomicIbuf.lkey,
        endpoint.atomicIbuf.rkey);
  }
  return endpoint;
}

void ShcaDeviceContext::ConnectEndpoint(const RdmaEndpointHandle& local,
                                        const RdmaEndpointHandle& remote, uint32_t qpId) {
  uint32_t localQpn = local.qpn;
  auto qpIt = qpPool.find(localQpn);
  assert(qpIt != qpPool.end());

  MORI_APP_TRACE("SHCA connecting endpoint: local_qpn={}, remote_qpn={}, qpId={}", localQpn,
                 remote.qpn, qpId);

  ShcaQpContainer* qp = qpIt->second.get();
  RdmaDevice* rdmaDevice = GetRdmaDevice();
  const ibv_port_attr* portAttr = rdmaDevice->GetPortAttr(local.portId);
  assert(portAttr);
  qp->ModifyRst2Init();
  qp->ModifyInit2Rtr(local, remote, *portAttr);
  qp->ModifyRtr2Rts();

  MORI_APP_TRACE("SHCA endpoint connected successfully: local_qpn={}, remote_qpn={}", localQpn,
                 remote.qpn);
}

/* ---------------------------------------------------------------------------------------------- */
/*                                           ShcaDevice                                           */
/* ---------------------------------------------------------------------------------------------- */
ShcaDevice::ShcaDevice(ibv_device* device) : RdmaDevice(device) {}
ShcaDevice::~ShcaDevice() {}

RdmaDeviceContext* ShcaDevice::CreateRdmaDeviceContext() {
  ibv_pd* pd = ibv_alloc_pd(defaultContext);
  return new ShcaDeviceContext(this, pd);
}

}  // namespace application
}  // namespace mori
