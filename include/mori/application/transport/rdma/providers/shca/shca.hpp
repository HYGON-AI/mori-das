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
#pragma once

#include <infiniband/shca_dv.h>
#include <infiniband/shca_ifc.h>
#include <infiniband/verbs.h>

#include <memory>
#include <unordered_map>

#include "mori/application/transport/rdma/rdma.hpp"

namespace mori {
namespace application {

static size_t GetShcaCqeSize() { return sizeof(shca_cqe64); }
static size_t GetShcaRqWqeSize() { return SHCA_RECV_WQE_BB; }
static size_t GetShcaSqWqeSize() { return SHCA_SEND_WQE_BB; }
static size_t GetShcaDbrSize() { return 8; }

class ShcaDeviceContext;

class ShcaCqContainer {
 public:
  ShcaCqContainer(ibv_context* context, const RdmaEndpointConfig& config);
  ~ShcaCqContainer();

 private:
  void DestroyCompletionQueue();

 public:
  ibv_context* context{nullptr};
  RdmaEndpointConfig config;
  uint32_t cqeNum{0};
  size_t cqSize{0};

  uint32_t cqn{0};
  void* cqUmemAddr{nullptr};
  void* cqDbrUmemAddr{nullptr};
  shcadv_devx_umem* cqUmem{nullptr};
  shcadv_devx_umem* cqDbrUmem{nullptr};
  shcadv_devx_uar* uar{nullptr};
  shca_dv_devx_obj* cq{nullptr};
};

class ShcaQpContainer {
 public:
  ShcaQpContainer(ibv_context* context, const RdmaEndpointConfig& config, uint32_t cqn,
                  uint32_t pdn, ShcaDeviceContext* deviceContext);
  ~ShcaQpContainer();

  void ModifyRst2Init();
  void ModifyInit2Rtr(const RdmaEndpointHandle& localHandle,
                      const RdmaEndpointHandle& remoteHandle, const ibv_port_attr& portAttr);
  void ModifyRtr2Rts();

  void* GetSqAddress() { return static_cast<char*>(qpUmemAddr) + sqAttrs.offset; }
  void* GetRqAddress() { return static_cast<char*>(qpUmemAddr) + rqAttrs.offset; }

 private:
  void ComputeQueueAttrs();
  void CreateQueuePair(uint32_t cqn, uint32_t pdn);
  void DestroyQueuePair();

 public:
  ibv_context* context{nullptr};
  ShcaDeviceContext* deviceContext{nullptr};
  RdmaEndpointConfig config;
  // qpUmemAddr is the GPU-visible address consumed by device kernels. With
  // host-mapped queue memory, qpUmemRegAddr is the distinct CPU address that
  // must be passed to DEVX for UMEM registration and hipHostFree on teardown.
  bool hostMappedQueueMemory{false};
  WorkQueueAttrs sqAttrs;
  WorkQueueAttrs rqAttrs;
  size_t qpTotalSize{0};

  uint32_t qpn{0};
  void* qpUmemAddr{nullptr};
  void* qpUmemRegAddr{nullptr};
  void* qpDbrUmemAddr{nullptr};
  shcadv_devx_umem* qpUmem{nullptr};
  shcadv_devx_umem* qpDbrUmem{nullptr};
  shcadv_devx_uar* qpUar{nullptr};
  void* qpUarPtr{nullptr};
  bool qpUarMapped{false};
  shca_dv_devx_obj* qp{nullptr};

  void* atomicIbufAddr{nullptr};
  size_t atomicIbufSize{0};
  ibv_mr* atomicIbufMr{nullptr};
};

class ShcaDeviceContext : public RdmaDeviceContext {
 public:
  ShcaDeviceContext(RdmaDevice* rdma_device, ibv_pd* inPd);
  ~ShcaDeviceContext() override;

  virtual RdmaEndpoint CreateRdmaEndpoint(const RdmaEndpointConfig&) override;
  virtual void ConnectEndpoint(const RdmaEndpointHandle& local, const RdmaEndpointHandle& remote,
                               uint32_t qpId = 0) override;

 private:
  std::unordered_map<uint32_t, std::unique_ptr<ShcaCqContainer>> cqPool;
  std::unordered_map<uint32_t, std::unique_ptr<ShcaQpContainer>> qpPool;
  uint32_t pdn{0};
};

class ShcaDevice : public RdmaDevice {
 public:
  ShcaDevice(ibv_device* device);
  ~ShcaDevice() override;

  RdmaDeviceContext* CreateRdmaDeviceContext() override;
};

}  // namespace application
}  // namespace mori
