// Copyright © 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#include <cstdio>

#include "mori/cco/cco.hpp"
#include "mori/utils/hip_compat.hpp"
#include "tests/cpp/cco/cco_test_harness.hpp"

using namespace mori::cco;

#define HCU_CORE_CHECK(expr)                                                               \
  do {                                                                                     \
    if (!(expr)) {                                                                         \
      std::fprintf(stderr, "[rank %d] HCU CCO core check failed: %s at %s:%d\n", g_rank, \
                   #expr, __FILE__, __LINE__);                                              \
      return 1;                                                                            \
    }                                                                                      \
  } while (0)

namespace {

constexpr size_t kPerRankVmmSize = 4ULL << 30;
constexpr size_t kWindowBytes = 4096;

int LocalRank(int worldRank) {
#ifdef MORI_WITH_MPI
  MPI_Comm localComm;
  MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, worldRank, MPI_INFO_NULL,
                      &localComm);
  int localRank = 0;
  MPI_Comm_rank(localComm, &localRank);
  MPI_Comm_free(&localComm);
  return localRank;
#else
  return worldRank;
#endif
}

ccoDevCommRequirements LsaOnlyRequirements() {
  ccoDevCommRequirements requirements = CCO_DEV_COMM_REQUIREMENTS_INITIALIZER;
  requirements.gdaConnectionType = CCO_GDA_CONNECTION_NONE;
  requirements.gdaContextCount = 0;
  requirements.gdaSignalCount = 0;
  requirements.gdaCounterCount = 0;
  requirements.lsaBarrierCount = 1;
  requirements.railGdaBarrierCount = 0;
  requirements.sdmaQueueCount = 0;
  requirements.barrierCount = 0;
  return requirements;
}

bool HasOnlyLsaResources(const ccoDevComm& devComm) {
  return devComm.gdaConnType == CCO_GDA_CONNECTION_NONE &&
         devComm.ibgda.endpoints == nullptr && devComm.ibgda.signalCount == 0 &&
         devComm.ibgda.counterCount == 0 && devComm.railGdaBarrier.nBarriers == 0 &&
         devComm.hybridLsaBarrier.nBarriers == 0 &&
         devComm.hybridRailGdaBarrier.nBarriers == 0 &&
         devComm.lsaBarrier.nBarriers == 1;
}

}  // namespace

int run_test(int rank, int nranks, const ccoUniqueId& uid) {
  g_rank = rank;

  int deviceCount = 0;
  HCU_CORE_CHECK(hipGetDeviceCount(&deviceCount) == hipSuccess && deviceCount > 0);
  HCU_CORE_CHECK(hipSetDevice(LocalRank(rank) % deviceCount) == hipSuccess);

  ccoComm* comm = nullptr;
  HCU_CORE_CHECK(ccoCommCreate(uid, nranks, rank, kPerRankVmmSize, &comm) == 0);
  HCU_CORE_CHECK(comm->handleType == static_cast<int>(hipMemHandleTypeFabricCompat));

  void* zero = reinterpret_cast<void*>(0x1);
  HCU_CORE_CHECK(ccoMemAlloc(comm, 0, &zero) == 0 && zero == nullptr);

  void* recycledA = nullptr;
  void* recycledB = nullptr;
  HCU_CORE_CHECK(ccoMemAlloc(comm, kWindowBytes, &recycledA) == 0);
  HCU_CORE_CHECK(ccoMemFree(comm, recycledA) == 0);
  HCU_CORE_CHECK(ccoMemAlloc(comm, kWindowBytes, &recycledB) == 0);
  HCU_CORE_CHECK(recycledA == recycledB);
  HCU_CORE_CHECK(ccoMemFree(comm, recycledB) == 0);

  void* buffer = nullptr;
  HCU_CORE_CHECK(ccoMemAlloc(comm, kWindowBytes, &buffer) == 0);
  HCU_CORE_CHECK(hipMemset(buffer, rank + 1, kWindowBytes) == hipSuccess);

  ccoWindow_t window = nullptr;
  HCU_CORE_CHECK(ccoWindowRegister(comm, buffer, kWindowBytes, &window) == 0);

  void* convenienceBuffer = nullptr;
  ccoWindow_t convenienceWindow = nullptr;
  HCU_CORE_CHECK(ccoWindowRegister(comm, kWindowBytes, &convenienceWindow,
                                   &convenienceBuffer) == 0);

  const ccoDevCommRequirements requirements = LsaOnlyRequirements();
  ccoDevComm first = {};
  ccoDevComm second = {};
  HCU_CORE_CHECK(ccoDevCommCreate(comm, &requirements, &first) == 0);
  HCU_CORE_CHECK(ccoDevCommCreate(comm, &requirements, &second) == 0);
  HCU_CORE_CHECK(first.rank == rank && second.rank == rank);
  HCU_CORE_CHECK(first.worldSize == nranks && second.worldSize == nranks);
  HCU_CORE_CHECK(HasOnlyLsaResources(first) && HasOnlyLsaResources(second));
  HCU_CORE_CHECK(first.resourceWindow != nullptr && second.resourceWindow != nullptr);
  HCU_CORE_CHECK(first.resourceWindow != second.resourceWindow);

  ccoWindowDevice hostWindow = {};
  HCU_CORE_CHECK(hipMemcpy(&hostWindow, window, sizeof(hostWindow), hipMemcpyDeviceToHost) ==
                 hipSuccess);
  ccoBarrierAll(comm);
  for (int peer = 0; peer < first.lsaSize; ++peer) {
    uint8_t value = 0;
    void* peerAddress =
        hostWindow.winBase + (static_cast<uint64_t>(peer) * hostWindow.stride4G << 32);
    HCU_CORE_CHECK(hipMemcpy(&value, peerAddress, sizeof(value), hipMemcpyDeviceToHost) ==
                   hipSuccess);
    const int worldPeer = first.myNodeStart + peer;
    HCU_CORE_CHECK(value == static_cast<uint8_t>(worldPeer + 1));
  }
  ccoBarrierAll(comm);

  HCU_CORE_CHECK(ccoDevCommDestroy(comm, &second) == 0);
  HCU_CORE_CHECK(ccoDevCommDestroy(comm, &first) == 0);
  HCU_CORE_CHECK(ccoWindowDeregister(comm, convenienceWindow) == 0);
  HCU_CORE_CHECK(ccoWindowDeregister(comm, window) == 0);
  HCU_CORE_CHECK(ccoMemFree(comm, convenienceBuffer) == 0);
  HCU_CORE_CHECK(ccoMemFree(comm, buffer) == 0);
  HCU_CORE_CHECK(ccoCommDestroy(comm) == 0);

  std::printf("[rank %d] PASS: HCU CCO core Fabric/LSA lifecycle\n", rank);
  return 0;
}

int main(int argc, char** argv) {
  return ccoTestMain(argc, argv, "HCU CCO core Fabric/LSA", "/tmp/hcu_cco_core_uid",
                     19892);
}
