// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT
#include <hip/hip_runtime.h>
#include "mori/shmem/shmem_device_kernels.hpp"
#include "mori/shmem/shmem_ibgda_kernels.hpp"
#include "src/application/topology/detail/probe_types.hpp"

// This module is private to each probe instance. It never registers with, or
// overwrites, the application's SHMEM module and does not recursively init SHMEM.
namespace mori::shmem {
__device__ __attribute__((visibility("default"))) GpuStates globalGpuStates;
}
using namespace mori;
using namespace mori::application::topology_detail;

extern "C" __global__ void MoriTopologyInit(ProbeState* state) {
  state->destination.peerPtrs = &state->remoteAddress;
  state->destination.peerRkeys = &state->remoteKey;
  shmem::globalGpuStates.numQpPerPe = 1;
  shmem::globalGpuStates.useVMMHeap = false;
  shmem::globalGpuStates.rdmaEndpoints = &state->endpoint;
}

template <core::ProviderType Provider>
__device__ void Transfer(ProbeState* state, size_t bytes, ProbeProgress* progress) {
  for (size_t offset = 0; offset < bytes; offset += 65536) {
    progress->stage = 1;
    progress->chunk = offset / 65536;
    __threadfence_system();
    const size_t count = bytes - offset < 65536 ? bytes - offset : 65536;
    shmem::ShmemPutMemNbiThreadKernelImpl<Provider>(
        application::SymmMemObjPtr{nullptr, &state->destination}, offset,
        application::SymmMemObjPtr{nullptr, &state->source}, offset, count, 0, 0);
  }
  progress->stage = 2;
  __threadfence_system();
  shmem::ShmemQuietThreadKernelImpl<Provider>(0, 0);
  progress->stage = 3;
  __threadfence_system();
}

extern "C" __global__ void MoriTopologyTransfer(ProbeState* state, size_t bytes,
                                                ProbeProgress* progress) {
  if (threadIdx.x != 0) return;
  switch (state->endpoint.GetProviderType()) {
#if defined(MORI_ENABLE_SHCA) || defined(MORI_DEVICE_NIC_SHCA)
    case core::SHCA: Transfer<core::SHCA>(state, bytes, progress); break;
#endif
    case core::MLX5: Transfer<core::MLX5>(state, bytes, progress); break;
    case core::BNXT: Transfer<core::BNXT>(state, bytes, progress); break;
    case core::PSD: Transfer<core::PSD>(state, bytes, progress); break;
    default: assert(false && "unsupported topology probe provider");
  }
}
