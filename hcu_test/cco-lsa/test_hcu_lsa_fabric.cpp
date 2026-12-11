// Copyright © 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#include <cstdio>
#include <cstdlib>
#include <vector>

#include "mori/cco/cco.hpp"
#include "tests/cpp/cco/cco_test_harness.hpp"

using namespace mori::cco;

#define HCU_CHECK(expr)                                                                      \
  do {                                                                                       \
    if (!(expr)) {                                                                           \
      std::fprintf(stderr, "[rank %d] HCU check failed: %s at %s:%d\n", g_rank, #expr,      \
                   __FILE__, __LINE__);                                                       \
      return 1;                                                                              \
    }                                                                                        \
  } while (0)

namespace {

constexpr size_t kPerRankVmmSize = 4ULL << 30;
constexpr size_t kWindowBytes = 4096;
constexpr int kLifecycleRounds = 3;

__global__ void FabricLsaKernel(ccoDevComm devComm, ccoWindow_t inputWindow,
                                ccoWindow_t outputWindow) {
  ccoCoopBlock block;
  ccoLsaBarrierSession<ccoCoopBlock> barrier(block, &devComm, ccoTeamLsa(devComm),
                                              devComm.lsaBarrier, 0);

  barrier.sync(block);
  int sum = 0;
  if (block.thread_rank() == 0) {
    for (int peer = 0; peer < devComm.lsaSize; ++peer) {
      sum += static_cast<int*>(ccoGetLsaPeerPtr(inputWindow, peer))[0];
    }
    for (int peer = 0; peer < devComm.lsaSize; ++peer) {
      static_cast<int*>(ccoGetLsaPeerPtr(outputWindow, peer))[devComm.lsaRank] = sum;
    }
  }
  barrier.sync(block);
}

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

}  // namespace

int run_test(int rank, int nranks, const ccoUniqueId& uid) {
  g_rank = rank;

  int deviceCount = 0;
  HCU_CHECK(hipGetDeviceCount(&deviceCount) == hipSuccess && deviceCount > 0);
  HCU_CHECK(hipSetDevice(LocalRank(rank) % deviceCount) == hipSuccess);

  ccoComm* comm = nullptr;
  HCU_CHECK(ccoCommCreate(uid, nranks, rank, kPerRankVmmSize, &comm) == 0);

  void* input = nullptr;
  ccoWindow_t inputWindow = nullptr;
  HCU_CHECK(ccoWindowRegister(comm, kWindowBytes, &inputWindow, &input) == 0);
  const int inputValue = rank + 1;
  HCU_CHECK(hipMemcpy(input, &inputValue, sizeof(inputValue), hipMemcpyHostToDevice) ==
            hipSuccess);

  ccoDevCommRequirements requirements = CCO_DEV_COMM_REQUIREMENTS_INITIALIZER;
  requirements.gdaConnectionType = CCO_GDA_CONNECTION_NONE;
  requirements.gdaContextCount = 0;
  requirements.gdaSignalCount = 0;
  requirements.gdaCounterCount = 0;
  requirements.lsaBarrierCount = 1;
  requirements.railGdaBarrierCount = 0;
  requirements.sdmaQueueCount = 0;
  requirements.barrierCount = 0;

  ccoDevComm devComm = {};
  HCU_CHECK(ccoDevCommCreate(comm, &requirements, &devComm) == 0);
  HCU_CHECK(devComm.gdaConnType == CCO_GDA_CONNECTION_NONE);
  HCU_CHECK(devComm.ibgda.endpoints == nullptr && devComm.ibgda.signalCount == 0 &&
            devComm.ibgda.counterCount == 0);
  HCU_CHECK(devComm.railGdaBarrier.nBarriers == 0 &&
            devComm.hybridLsaBarrier.nBarriers == 0 &&
            devComm.hybridRailGdaBarrier.nBarriers == 0);
  HCU_CHECK(devComm.lsaBarrier.nBarriers == 1);

  const int expected = nranks * (nranks + 1) / 2;
  for (int round = 0; round < kLifecycleRounds; ++round) {
    void* output = nullptr;
    ccoWindow_t outputWindow = nullptr;
    HCU_CHECK(ccoWindowRegister(comm, kWindowBytes, &outputWindow, &output) == 0);
    HCU_CHECK(hipMemset(output, 0, kWindowBytes) == hipSuccess);

    FabricLsaKernel<<<1, 64>>>(devComm, inputWindow, outputWindow);
    HCU_CHECK(hipGetLastError() == hipSuccess);
    HCU_CHECK(hipDeviceSynchronize() == hipSuccess);

    std::vector<int> results(nranks, 0);
    HCU_CHECK(hipMemcpy(results.data(), output, sizeof(int) * nranks,
                        hipMemcpyDeviceToHost) == hipSuccess);
    for (int source = 0; source < nranks; ++source) {
      HCU_CHECK(results[source] == expected);
    }

    ccoBarrierAll(comm);
    HCU_CHECK(ccoWindowDeregister(comm, outputWindow) == 0);
    HCU_CHECK(ccoMemFree(comm, output) == 0);
    ccoBarrierAll(comm);
  }

  HCU_CHECK(ccoDevCommDestroy(comm, &devComm) == 0);
  HCU_CHECK(ccoWindowDeregister(comm, inputWindow) == 0);
  HCU_CHECK(ccoMemFree(comm, input) == 0);
  HCU_CHECK(ccoCommDestroy(comm) == 0);

  std::printf("[rank %d] PASS: HCU Fabric LSA lifecycle, barrier and sum allreduce\n", rank);
  return 0;
}

int main(int argc, char** argv) {
  return ccoTestMain(argc, argv, "HCU CCO Fabric LSA", "/tmp/hcu_cco_lsa_uid", 19893);
}
