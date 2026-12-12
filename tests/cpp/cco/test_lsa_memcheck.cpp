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

/*
 * LSA resource leak checker
 *
 * Repeatedly creates and destroys:
 *   - ccoComm               (once, outer)
 *   - ccoWindow pairs       (window-iters times)
 *   - ccoDevComm            (devcomm-iters times, inside each window iter)
 *
 * The leak signal is monotonic free-memory loss across iterations (sample
 * hipMemGetInfo() externally, e.g. with rocm-smi) plus any failed call.
 *
 * Size and loop counts are configurable so the same binary can serve as a
 * light smoke pass or the full 8 GiB x 100 stress loop:
 *
 *   --window-bytes  <size>   bytes per registered window      (default 8G)
 *   --window-iters  <n>      register/deregister rounds       (default 100)
 *   --devcomm-iters <n>      DevComm create/destroy per round (default 1)
 *   --vmm-bytes     <size>   per-rank VMM slot                (default auto:
 *                            max(4 GiB, 2 x window-bytes))
 *
 * Sizes accept a binary suffix: 256M, 1G, 8GiB, 4096K, plain bytes.
 * The same knobs are also readable from the environment (command line wins):
 *
 *   CCO_MEMCHECK_WINDOW_BYTES, CCO_MEMCHECK_WINDOW_ITERS,
 *   CCO_MEMCHECK_DEVCOMM_ITERS, CCO_MEMCHECK_VMM_BYTES
 *
 * The environment is the convenient form under mpirun/CTest, which forwards
 * it to every rank. The per-rank slot must hold one window plus the DevComm
 * resources, and nranks x per-rank-slot is reserved as one flat VA at
 * ccoCommCreate; a slot that is too small fails with "slot exhausted" and a
 * total that exceeds the platform VA limit fails in hipMemAddressReserve
 * (a 256 GiB per-process cap on DTK was measured on gfx938).
 *
 * Run:
 *   mpirun -np <N> --allow-run-as-root \
 *     ./build/examples/lsa_memcheck \
 *     [--window-bytes 256M] [--window-iters 10] [--devcomm-iters 1] \
 *     [--vmm-bytes 1G]
 */

#include <cassert>
#include <cctype>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>

#include "cco_test_harness.hpp"
#include "mori/cco/cco.hpp"  // CCO single header (host + device)

// Always-on check: these tests build under -DNDEBUG (Release), where CCO_MUST()
// would drop the wrapped expression together with its side effects. CCO_MUST
// always evaluates expr and aborts the rank on failure (mpirun then tears down
// the whole job).
#define CCO_MUST(expr)                                                                    \
  do {                                                                                    \
    if (!(expr)) {                                                                        \
      std::fprintf(stderr, "[cco lsa test] CHECK FAILED: %s at %s:%d\n", #expr, __FILE__, \
                   __LINE__);                                                             \
      std::abort();                                                                       \
    }                                                                                     \
  } while (0)

// Tests build with -DNDEBUG (Release), which strips assert(). Re-define an
// always-on check so the assert(...)-style error handling below stays effective.
#undef assert
#define assert(expr)                                                                         \
  do {                                                                                       \
    if (!(expr)) {                                                                           \
      std::fprintf(stderr, "[rank %d] check failed: %s at %s:%d\n", g_rank, #expr, __FILE__, \
                   __LINE__);                                                                \
      std::exit(1);                                                                          \
    }                                                                                        \
  } while (0)

using namespace mori::cco;

// ── configurable knobs ─────────────────────────────────────────────────────
//
// Defaults reproduce the original 8 GiB x 100 leak loop. The per-rank VMM slot
// defaults to max(4 GiB, 2 x window) instead of the historical "0 = whole GPU
// memory": ccoCommCreate reserves nranks x slot of flat VA in one call, so a
// whole-GPU slot overflows the per-process address cap as soon as more than one
// rank shares the node (144 GiB x 2 = 288 GiB on a 256 GiB cap, measured on DTK
// gfx938).
struct MemcheckConfig {
  size_t windowBytes = 8ULL << 30;
  int windowIters = 100;
  int devcommIters = 1;
  size_t perRankVmm = 0;  // 0 = derive from windowBytes
};

static MemcheckConfig g_cfg;

static constexpr size_t kFourGiB = 4ULL << 30;
static constexpr size_t kDefaultVaLimit = 256ULL << 30;

static void FormatBytes(size_t bytes, char* out, size_t outSize) {
  if (bytes >= (1ULL << 30)) {
    std::snprintf(out, outSize, "%.2f GiB", static_cast<double>(bytes) / (1ULL << 30));
  } else if (bytes >= (1ULL << 20)) {
    std::snprintf(out, outSize, "%.2f MiB", static_cast<double>(bytes) / (1ULL << 20));
  } else {
    std::snprintf(out, outSize, "%zu B", bytes);
  }
}

// Bytes with an optional binary suffix: "4096", "8K", "256M", "8G", "1GiB".
static bool ParseByteSize(const char* text, size_t* out) {
  if (text == nullptr || *text == '\0') return false;
  errno = 0;
  char* end = nullptr;
  unsigned long long value = std::strtoull(text, &end, 0);
  if (errno != 0 || end == text) return false;
  unsigned long long multiplier = 1;
  if (*end != '\0') {
    switch (std::tolower(static_cast<unsigned char>(*end))) {
      case 'k': multiplier = 1ULL << 10; break;
      case 'm': multiplier = 1ULL << 20; break;
      case 'g': multiplier = 1ULL << 30; break;
      case 't': multiplier = 1ULL << 40; break;
      default: return false;
    }
    for (++end; *end == 'i' || *end == 'I' || *end == 'b' || *end == 'B'; ++end) {
    }
  }
  if (*end != '\0') return false;
  if (value == 0 || value > std::numeric_limits<size_t>::max() / multiplier) return false;
  *out = static_cast<size_t>(value * multiplier);
  return true;
}

static bool ParsePositiveInt(const char* text, int* out) {
  if (text == nullptr || *text == '\0') return false;
  errno = 0;
  char* end = nullptr;
  long value = std::strtol(text, &end, 10);
  if (errno != 0 || end == text || *end != '\0') return false;
  if (value <= 0 || value > std::numeric_limits<int>::max()) return false;
  *out = static_cast<int>(value);
  return true;
}

static const char* EnvValue(const char* name) {
  const char* value = std::getenv(name);
  return (value != nullptr && *value != '\0') ? value : nullptr;
}

static void PrintMemcheckUsage(const char* program) {
  std::fprintf(stderr,
               "usage: %s [--window-bytes <size>] [--window-iters <n>] "
               "[--devcomm-iters <n>] [--vmm-bytes <size>]\n"
               "  <size> accepts a binary suffix: 256M, 1G, 8GiB, 4096K\n"
               "  env: CCO_MEMCHECK_WINDOW_BYTES / _WINDOW_ITERS / "
               "_DEVCOMM_ITERS / _VMM_BYTES\n",
               program);
}

enum class KnobResult { kUnknown, kOk, kInvalid };

static KnobResult ApplyMemcheckKnob(const char* name, const char* value, MemcheckConfig* cfg,
                                    std::string* error) {
  bool ok = true;
  if (std::strcmp(name, "window-bytes") == 0) {
    ok = ParseByteSize(value, &cfg->windowBytes);
  } else if (std::strcmp(name, "window-iters") == 0) {
    ok = ParsePositiveInt(value, &cfg->windowIters);
  } else if (std::strcmp(name, "devcomm-iters") == 0) {
    ok = ParsePositiveInt(value, &cfg->devcommIters);
  } else if (std::strcmp(name, "vmm-bytes") == 0) {
    ok = ParseByteSize(value, &cfg->perRankVmm);
  } else {
    return KnobResult::kUnknown;
  }
  if (!ok) {
    *error = std::string("invalid value for ") + name + ": '" +
             (value != nullptr ? value : "") + "'";
    return KnobResult::kInvalid;
  }
  return KnobResult::kOk;
}

// Precedence: command line > environment > built-in default.
static bool ParseMemcheckConfig(int argc, char** argv, std::string* error, bool* help) {
  MemcheckConfig cfg;
  *help = false;

  const struct {
    const char* env;
    const char* knob;
  } kEnvKnobs[] = {
      {"CCO_MEMCHECK_WINDOW_BYTES", "window-bytes"},
      {"CCO_MEMCHECK_WINDOW_ITERS", "window-iters"},
      {"CCO_MEMCHECK_DEVCOMM_ITERS", "devcomm-iters"},
      {"CCO_MEMCHECK_VMM_BYTES", "vmm-bytes"},
  };
  for (const auto& entry : kEnvKnobs) {
    const char* value = EnvValue(entry.env);
    if (value == nullptr) continue;
    if (ApplyMemcheckKnob(entry.knob, value, &cfg, error) == KnobResult::kInvalid) {
      *error = std::string(entry.env) + ": " + *error;
      return false;
    }
  }

  for (int i = 1; i < argc; ++i) {
    const char* arg = argv[i];
    if (std::strcmp(arg, "--help") == 0 || std::strcmp(arg, "-h") == 0) {
      *help = true;
      return true;
    }
    // Non-flag positional args belong to the launch harness (rank count).
    if (std::strncmp(arg, "--", 2) != 0) continue;

    const char* name = arg + 2;
    const char* value = nullptr;
    std::string knob;
    if (const char* eq = std::strchr(name, '=')) {
      knob.assign(name, static_cast<size_t>(eq - name));
      value = eq + 1;
    } else {
      knob = name;
      if (i + 1 >= argc) {
        *error = std::string("missing value for ") + arg;
        return false;
      }
      value = argv[++i];
    }
    const KnobResult result = ApplyMemcheckKnob(knob.c_str(), value, &cfg, error);
    if (result == KnobResult::kInvalid) return false;
    // kUnknown: harness flags (--rank, --world, --uid-file, --gpu-offset,
    // --gen-uid) are re-parsed by ccoTestMain; leave them untouched.
  }

  if (cfg.perRankVmm == 0) {
    if (cfg.windowBytes > (std::numeric_limits<size_t>::max() >> 1)) {
      *error = "window-bytes is too large";
      return false;
    }
    size_t vmm = cfg.windowBytes * 2;
    if (vmm < kFourGiB) vmm = kFourGiB;
    cfg.perRankVmm = (vmm + kFourGiB - 1) / kFourGiB * kFourGiB;
  }
  if (cfg.perRankVmm < cfg.windowBytes) {
    *error = "vmm-bytes must be at least window-bytes";
    return false;
  }

  g_cfg = cfg;
  return true;
}

// ── tiny barrier kernel — just enough to exercise the DevComm ──────────────
__global__ void lsa_barrier_kernel(ccoDevComm devComm) {
  ccoCoopBlock coop;
  ccoLsaBarrierSession<ccoCoopBlock> bar(coop, &devComm, ccoTeamLsa(devComm), devComm.lsaBarrier,
                                         0);
  bar.sync(coop);
}

// ── main ───────────────────────────────────────────────────────────────────
int run_test(int rank, int nranks, const mori::cco::ccoUniqueId& uid) {
  g_rank = rank;

  const size_t window_bytes = g_cfg.windowBytes;
  const int window_iters = g_cfg.windowIters;
  const int devcomm_iters = g_cfg.devcommIters;

  // ccoCommCreate reserves nranks x slot of flat VA in a single call. Warn
  // before the driver turns this into an opaque out-of-memory.
  const size_t total_va = g_cfg.perRankVmm * static_cast<size_t>(nranks);
  size_t va_limit = kDefaultVaLimit;
  if (const char* v = EnvValue("CCO_MEMCHECK_VA_LIMIT_BYTES")) {
    size_t parsed = 0;
    if (ParseByteSize(v, &parsed)) va_limit = parsed;
  }

  if (rank == 0) {
    char window_text[32], vmm_text[32], va_text[32], limit_text[32];
    FormatBytes(window_bytes, window_text, sizeof(window_text));
    FormatBytes(g_cfg.perRankVmm, vmm_text, sizeof(vmm_text));
    FormatBytes(total_va, va_text, sizeof(va_text));
    FormatBytes(va_limit, limit_text, sizeof(limit_text));
    printf("lsa_memcheck: nranks=%d window=%s window_iters=%d devcomm_iters=%d "
           "per_rank_vmm=%s total_va=%s (limit %s)\n\n",
           nranks, window_text, window_iters, devcomm_iters, vmm_text, va_text, limit_text);
    fflush(stdout);
    if (total_va > va_limit) {
      std::fprintf(stderr,
                   "[rank 0] warning: total VA %s exceeds the %s per-process limit; "
                   "ccoCommCreate will fail in hipMemAddressReserve. Lower --window-bytes "
                   "or --vmm-bytes.\n",
                   va_text, limit_text);
      std::fflush(stderr);
    }
  }

  // Bind each rank to its own GPU BEFORE ccoCommCreate. ccoCommCreate calls
  // hipGetDevice() and pins all allocations to the current device, so without
  // this every rank would land on GPU 0 (all 8 GB windows stacked on PE0).
  int hipDevCount = 0;
  CCO_MUST(hipGetDeviceCount(&hipDevCount) == hipSuccess);
  CCO_MUST(hipSetDevice(rank % hipDevCount) == hipSuccess);

  mori::cco::ccoComm* comm = nullptr;
  if (ccoCommCreate(uid, nranks, rank, /*perRankVmmSize=*/g_cfg.perRankVmm, &comm) != 0) {
    fprintf(stderr, "[rank %d] CommCreate failed\n", rank);
    return 1;
  }

  // ── Phase 2: window + devcomm leak loop ──
  for (int wi = 0; wi < window_iters; wi++) {
    // Register a window pair.
    const size_t winBytes = window_bytes;
    void* buf = nullptr;
    ccoWindow_t win = nullptr;
    CCO_MUST(ccoWindowRegister(comm, winBytes, &win, &buf) == 0);

    // ── DevComm loop ──
    for (int di = 0; di < devcomm_iters; di++) {
      ccoDevCommRequirements reqs = CCO_DEV_COMM_REQUIREMENTS_INITIALIZER;
      reqs.gdaConnectionType = CCO_GDA_CONNECTION_NONE;
      reqs.lsaBarrierCount = 1;

      // Host struct, filled in place; kernel takes it by value.
      ccoDevComm devComm{};
      CCO_MUST(ccoDevCommCreate(comm, &reqs, &devComm) == 0);

      // Exercise the barrier so the DevComm is actually used.
      lsa_barrier_kernel<<<1, 64>>>(devComm);
      CCO_MUST(hipDeviceSynchronize() == hipSuccess);

      ccoDevCommDestroy(comm, &devComm);
    }

    printf("rank[%d] ccoWindowDeregister %d/%d\n", rank, wi, window_iters);

    // Deregister window.
    ccoWindowDeregister(comm, win);
    ccoMemFree(comm, buf);

    // Barrier: ensure every rank has torn down its peer mappings of this
    // window (in ccoWindowDeregister) and freed its slot before any rank
    // reuses the same flat VA in the next iteration. Without this, one rank's
    // next-iter hipMemMap at the reused VA can race a peer that still holds the
    // old dma-buf mapping, causing hsa_amd_vmem_map to fail.
    ccoBarrierAll(comm);
  }

  // ── Teardown ──
  // cco owns the internal socket bootstrap (built from the unique id) and tears
  // it down in ccoCommDestroy. MPI is only our launcher + id broadcast, so we
  // finalize it ourselves.
  ccoCommDestroy(comm);
  printf("[rank %d] PASSED\n", rank);
  return 0;
}

int main(int argc, char** argv) {
  std::string error;
  bool help = false;
  if (!ParseMemcheckConfig(argc, argv, &error, &help)) {
    std::fprintf(stderr, "lsa_memcheck: %s\n", error.c_str());
    PrintMemcheckUsage(argv[0]);
    return 2;
  }
  if (help) {
    PrintMemcheckUsage(argv[0]);
    return 0;
  }
  return ccoTestMain(argc, argv, "CCO LSA memcheck", "/tmp/cco_lsa_memcheck_uid", 19884);
}
