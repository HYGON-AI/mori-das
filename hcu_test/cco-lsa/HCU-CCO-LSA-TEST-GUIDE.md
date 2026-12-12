# HCU gfx938 CCO/LSA 适配验证指南

本文说明如何在 HCU gfx938 超节点上构建并运行 `hcu_test/cco-lsa` 测试套件，用于验证
DTK Fabric memory + LSA 路径的适配是否正确。

- 适用代码：`mori-1.2.5-develop` 分支，HCU 适配提交 `71c8bc39`、`7696ea28`、`92bdbacb`
- 适用硬件：Hygon HCU gfx938（`BW1301_LC`）超节点
- 适用 SDK：DTK（`/opt/dtk`，`DTK_VERSION=dtk2610`）
- 测试范围：CCO core / Fabric ABI / LSA（barrier、allreduce、memcheck）
- 不覆盖：GDA、SDMA。这些用例不注册进本套件，测试进程内也被强制
  `CCO_GDR_CAPABLE=0`、`MORI_ENABLE_SDMA=0`

> `gfx936` 只做编译验证，**不允许**运行本套件。本文所有命令均只编译 `gfx938`。

---

## 1. 验收标准

以下三条全部满足即视为本次适配验证通过：

1. `ctest -L hcu` 输出 `100% tests passed, 0 tests failed out of 13`；
   其中两条 memcheck 用例必须按第 4.4 节改用 1 GiB 及以下窗口（默认 8 GiB 会触发
   第 8 节已知问题）；
2. 每个 MPI 用例的每个 rank 都打印了自己的 `PASS` 行（见第 5 节）；
3. 无 `FAIL`、`CHECK FAILED`、`HIP error`、超时或 MPI 异常退出。

单个用例断言通过但进程被 MPI 判为异常退出，也计为失败（见第 7.1 节）。

---

## 2. 环境前置检查

所有检查都在目标超节点上执行。

### 2.1 确认 SDK 与 GPU

```bash
echo "$DTK_VERSION"                 # 期望 dtk2610
/opt/dtk/bin/hipcc --version        # 期望 clang/dcc 17.0.0
/opt/dtk/bin/rocminfo | grep -E "Marketing Name|amdgcn-amd-amdhsa" | sort -u
```

期望能看到 `gfx938`（本机为 `BW1301_LC`），且**不应**出现 `gfx936` 设备。

```bash
/opt/dtk/bin/hy-smi        # 或 /opt/dtk/bin/rocm-smi
```

确认 2-rank 用例至少 2 张、8-rank 用例至少 8 张 gfx938 DCU 处于空闲状态
（`HCU%` 接近 0、显存占用接近 0）。测试按 local rank 映射
`hipSetDevice(localRank % deviceCount)`，不会主动抢占已有进程。

### 2.2 确认 MPI 与构建工具

```bash
which cmake ninja ctest mpirun
/opt/mpi/bin/mpirun --version       # 本机核对版本：Open MPI 5.0.3
ls /dev/kfd
```

本机 MPI 在 `/opt/mpi`，已在 `PATH`/`LD_LIBRARY_PATH` 中。

### 2.3 确认 DTK 被 CMake 正确识别

配置阶段日志应出现：

```text
Mori GPU arch: gfx938 (from GPU_TARGETS)
Mori device config: arch=gfx938, nic=..., define=...
```

`MORI_USE_DTK` 由 `cmake/MoriDetectDevice.cmake` 调用
`tools/detect_hip_sdk.sh` 自动探测 `/opt/dtk` 得出，**无需手工传参**。只有
`MORI_USE_DTK=1` 且 `BUILD_TESTS=ON` 时，顶层的
`add_subdirectory(hcu_test)` 才会生效。

---

## 3. 构建

### 3.1 配置

在仓库根目录执行（使用独立构建目录，避免覆盖原有产品构建 `build/`）：

```bash
cd /root/a_mori_1.2.5_hygon/mori

cmake -G Ninja -S . -B build-hcu-test \
  -DCMAKE_BUILD_TYPE=Release \
  -DGPU_TARGETS=gfx938 \
  -DBUILD_TESTS=ON \
  -DWITH_MPI=ON \
  -DBUILD_APPLICATION=ON \
  -DBUILD_SHMEM=ON \
  -DBUILD_CCO=ON \
  -DBUILD_EXAMPLES=OFF \
  -DBUILD_BENCHMARK=OFF \
  -DBUILD_OPS=OFF \
  -DBUILD_IO=OFF \
  -DBUILD_COLLECTIVE=OFF \
  -DBUILD_PYBINDS=OFF \
  -DBUILD_METRICS=OFF \
  -DMPI_CXX_COMPILER=/opt/mpi/bin/mpicxx
```

关键选项说明：

| 选项 | 作用 |
| --- | --- |
| `GPU_TARGETS=gfx938` | DTK 构建只允许 `gfx936;gfx938`；这里只编 gfx938，避免误跑 gfx936 产物 |
| `BUILD_TESTS=ON` | 注册 `tests/cpp` 与 `hcu_test/cco-lsa` 的 CTest |
| `WITH_MPI=ON` | 2/8-rank 用例通过 `mpiexec` 启动，并把 `MORI_WITH_MPI` 编进用例 |
| `BUILD_APPLICATION/SHMEM/CCO=ON` | `mori_cco` 及其依赖库；其余库关闭以缩短构建时间 |
| `MPI_CXX_COMPILER` | 固定 MPI wrapper，确保 CTest 使用 `/opt/mpi/bin/mpiexec` |

注意：`BUILD_TESTS=ON` 会触发 `tests/cpp` 的 `FetchContent` 拉取 googletest
（首次配置需要访问 GitHub；离线环境可用
`-DFETCHCONTENT_SOURCE_DIR_GOOGLETEST=<本地 googletest 源码目录>`）。

### 3.2 编译 HCU 测试目标

```bash
ninja -C build-hcu-test -j "$(nproc)" \
  test_hcu_fabric_abi \
  test_hcu_cco_core \
  test_hcu_lsa_fabric \
  test_hcu_cco_fabric_probe_last_error \
  test_hcu_cco_team \
  test_hcu_lsa_barrier \
  test_hcu_lsa_allreduce \
  test_hcu_lsa_memcheck
```

产物位于 `build-hcu-test/hcu_test/cco-lsa/`。

### 3.3 确认 CTest 注册结果

```bash
cd build-hcu-test
ctest -N -L hcu
```

应看到 13 条用例（第 5 节表格）。MPI 用例的启动命令形如：

```text
/opt/mpi/bin/mpiexec --allow-run-as-root -n 8 <test_binary>
```

`--allow-run-as-root` 已由 `hcu_test/cco-lsa/CMakeLists.txt` 写入，无需手工添加。

---

## 4. 运行测试

### 4.1 运行完整套件（推荐）

```bash
cd /root/a_mori_1.2.5_hygon/mori/build-hcu-test
ctest -L hcu --output-on-failure
```

建议串行执行（默认 `-j1`），避免多组 8-rank 用例同时占用 DCU。

CTest 已为每个 MPI 用例注入：

```text
CCO_GDR_CAPABLE=0
MORI_ENABLE_SDMA=0
```

确保验证的是纯 CCO/LSA 路径，不会落到 GDA 或 SDMA 上。

### 4.2 只跑某类用例

```bash
ctest -L hcu -R hcu_cco_lsa_fabric --output-on-failure   # Fabric + LSA
ctest -L hcu -R hcu_cco_core --output-on-failure         # CCO 生命周期
ctest -L hcu -R hcu_cco_lsa_barrier --output-on-failure  # LSA barrier
```

### 4.3 手工运行单个二进制（排查时使用）

手工运行时 CTest 的环境注入不再生效，必须自己导出：

```bash
cd build-hcu-test
export CCO_GDR_CAPABLE=0 MORI_ENABLE_SDMA=0
# 可选：指定 rendezvous 网卡；不设置时取第一个非 loopback 网卡
export MORI_SOCKET_IFNAME=enp23s0u2c2

# 单进程用例
./hcu_test/cco-lsa/test_hcu_fabric_abi
./hcu_test/cco-lsa/test_hcu_cco_team

# MPI 用例
/opt/mpi/bin/mpiexec --allow-run-as-root -n 2 \
  ./hcu_test/cco-lsa/test_hcu_cco_core
```

`MORI_SOCKET_IFNAME` 只影响 rank 0 生成 CCO unique id 的 socket 地址；单机测试
可以不设，多机或存在 docker0/tailscale 等多网卡时必须设为所有 rank 可达的
物理网卡。

### 4.4 memcheck 参数（窗口大小 / 轮数）

`hcu_cco_lsa_memcheck_{2,8}rank` 的负载大小可配置，用于在驱动问题排查时做二分，
不必改源码：

| 参数 | 环境变量 | 默认 | 说明 |
| --- | --- | ---: | --- |
| `--window-bytes` | `CCO_MEMCHECK_WINDOW_BYTES` | `8G` | 每轮注册的窗口大小，支持 `256M` / `1G` / `8GiB` 后缀 |
| `--window-iters` | `CCO_MEMCHECK_WINDOW_ITERS` | `100` | 注册/注销轮数 |
| `--devcomm-iters` | `CCO_MEMCHECK_DEVCOMM_ITERS` | `1` | 每轮内 DevComm 创建/销毁次数 |
| `--vmm-bytes` | `CCO_MEMCHECK_VMM_BYTES` | 自动 = max(4 GiB, 2×窗口) | 每 rank 的 VMM 槽位 |

命令行优先于环境变量。注意 `nranks × VMM 槽位` 会一次性预留为平面 VA，DTK 的
单进程上限约为 256 GiB；测试启动时会打印实际配置，超过上限会给出告警。

```bash
# 手工：8 rank，1 GiB 窗口 × 100 轮
CCO_GDR_CAPABLE=0 MORI_ENABLE_SDMA=0 \
/opt/mpi/bin/mpiexec --allow-run-as-root -n 8 \
  ./hcu_test/cco-lsa/test_hcu_lsa_memcheck --window-bytes 1G --window-iters 100

# 或在配置期改，ctest 直接生效
cmake -S . -B build-hcu-test \
  -DHCU_CCO_MEMCHECK_WINDOW_BYTES=1G -DHCU_CCO_MEMCHECK_WINDOW_ITERS=100
```

> **`ccoCommCreate(..., perRankVmmSize=0, ...)` 的默认值**：DTK 构建下现在取
> **4 GiB/rank**（32 rank 共 128 GiB，为实测 256 GiB 上限的一半）；ROCm 构建
> 保持"整卡显存"的原有默认。若业务需要更大的对称内存槽位，必须显式传入，
> 并注意 `lsaSize × 槽位` 不要超过 `CCO_MAX_PROCESS_VA`（默认 256 GiB）。
> 各 rank 传入的槽位大小必须一致，不一致会在 create 阶段直接报错。

> **不要用默认的 8G × 8 rank 跑满轮数**，见第 8 节已知问题。

---

## 5. 用例清单与通过标志

| # | CTest 名称 | 验证内容 | Rank | 超时 | 通过标志 |
| -: | --- | --- | ---: | ---: | --- |
| 1 | `hcu_cco_fabric_abi` | DTK Fabric token/VMM ABI 探测 | 1 | 300s | `PASS: SDK=DTK tokenBytes=256 handleType=0x8 ...` |
| 2 | `hcu_cco_core_2rank` | CCO Comm/Mem/Window/DevComm 生命周期、Fabric 选择、LSA 对端读 | 2 | 300s | `[rank N] PASS: HCU CCO core Fabric/LSA lifecycle` |
| 3 | `hcu_cco_core_8rank` | 同上，8 rank | 8 | 300s | 同上 |
| 4 | `hcu_cco_lsa_fabric_2rank` | 持久 A 窗口 + 3 轮 B 窗口、LSA barrier、load/store、sum allreduce | 2 | 300s | `[rank N] PASS: HCU Fabric LSA lifecycle, barrier and sum allreduce` |
| 5 | `hcu_cco_lsa_fabric_8rank` | 同上，8 rank | 8 | 300s | 同上 |
| 6 | `hcu_cco_fabric_probe_last_error_2rank` | Fabric probe 后 HIP sticky error 清理 | 2 | 300s | `[rank N] PASS (handleType=8)` |
| 7 | `hcu_cco_team` | team 描述符与 rank 映射（host-only） | 1 | 300s | `=== PASSED (0 failures) ===` |
| 8 | `hcu_cco_lsa_barrier_2rank` | 上游全部 LSA barrier UT | 2 | 300s | `[rank N] PASSED` |
| 9 | `hcu_cco_lsa_barrier_8rank` | 同上，8 rank | 8 | 300s | 同上 |
| 10 | `hcu_cco_lsa_allreduce_2rank` | block/warp/thread 多 slot LSA allreduce | 2 | 300s | `[rank N] PASSED` |
| 11 | `hcu_cco_lsa_allreduce_8rank` | 同上，8 rank | 8 | 300s | 同上 |
| 12 | `hcu_cco_lsa_memcheck_2rank` | 反复注册/注销窗口 + DevComm 生命周期（负载可配置，默认 8 GiB × 100） | 2 | 1800s | `[rank N] PASSED` |
| 13 | `hcu_cco_lsa_memcheck_8rank` | 同上，8 rank | 8 | 1800s | 同上 |

补充说明：

- 表 2/3 的 core 用例会显式断言 `comm->handleType == hipMemHandleTypeFabricCompat`
  （值 `0x8`），并断言 DevComm 只持有 LSA 资源（无 GDA endpoint/signal/counter、
  无 hybrid barrier、`lsaBarrier.nBarriers == 1`）。
- 表 4/5 的 fabric 用例会让每个 rank 对所有 LSA peer 求和，期望值
  `nranks * (nranks + 1) / 2`，逐 slot 校验。
- 表 7 的 `hcu_cco_team` 是 host-only，不创建 GPU 上下文，可在无卡环境先跑。
- 表 12/13 在 HCU 上**不得使用默认的 8 GiB 窗口跑 8 rank**，见第 8 节；
  验收请在 1 GiB 及以下窗口进行（如 `--window-bytes 1G --window-iters 100`）。

---

## 6. 结果记录模板

| 用例 | 结果 | 耗时 | 失败 rank / 备注 |
| --- | --- | ---: | --- |
| hcu_cco_fabric_abi |  |  |  |
| hcu_cco_core_2rank |  |  |  |
| hcu_cco_core_8rank |  |  |  |
| hcu_cco_lsa_fabric_2rank |  |  |  |
| hcu_cco_lsa_fabric_8rank |  |  |  |
| hcu_cco_fabric_probe_last_error_2rank |  |  |  |
| hcu_cco_team |  |  |  |
| hcu_cco_lsa_barrier_2rank |  |  |  |
| hcu_cco_lsa_barrier_8rank |  |  |  |
| hcu_cco_lsa_allreduce_2rank |  |  |  |
| hcu_cco_lsa_allreduce_8rank |  |  |  |
| hcu_cco_lsa_memcheck_2rank |  |  |  |
| hcu_cco_lsa_memcheck_8rank |  |  |  |

同时保存：

```bash
cd build-hcu-test
ctest -L hcu --output-on-failure 2>&1 | tee "hcu-ctest-$(date +%Y%m%d-%H%M).log"
git -C /root/a_mori_1.2.5_hygon/mori rev-parse HEAD
```

---

## 7. 常见问题排查

### 7.1 `prterun has exited due to process rank 0 ... exiting improperly`

现象：每个 rank 都打印了 `PASS`，但 `mpiexec` 返回 1，CTest 判失败。

原因：测试 harness 在 MPI 模式下退出前没有调用 `MPI_Finalize()`。Open MPI 5
（PRRTE）把"未 finalize 即退出"视为异常终止。修复方式是在
`tests/cpp/cco/cco_test_harness.hpp` 的 MPI 分支中，`run_test()` 返回后补一次
`MPI_Finalize()`（仅当 MPI 由 harness 自己 `MPI_Init` 时）：

```cpp
int rc = run_test(rank, nranks, uid);
if (!mpiInitialized) MPI_Finalize();
return rc;
```

修改后重新编译第 3.2 节的目标即可。这是通用 MPI 资源释放修正，不改变任何断言。

### 7.2 `ccoGetUniqueId failed (set MORI_SOCKET_IFNAME=<iface>)`

rank 0 找不到可用网卡或端口。显式指定一个 up 状态的物理网卡：

```bash
export MORI_SOCKET_IFNAME=enp23s0u2c2   # 按现场网卡名替换
```

多机场景必须保证该网卡地址在所有 rank 上可达。

### 7.3 `FAIL: granularity query ...` / `FAIL: hipMemCreate ...`

Fabric ABI 探测失败，优先检查：

- 当前运行设备确实是 gfx938，而非 gfx936；
- DCU 未被其他进程占用（`hy-smi`），必要时复位；
- DTK 驱动与 runtime 版本匹配（`/opt/dtk` 环境变量、`LD_LIBRARY_PATH`）。

### 7.4 `[ROCT-Thunk-Interface ... WARNING]: Version mismatch`

DTK thunk 的版本提示，不影响测试结果，可忽略；但若同时出现 HIP error 或
`hipMemCreate` 失败，则需先解决驱动/runtime 版本匹配问题。

### 7.5 `Warning: Resource leak detected by SharedSignalPool, N Signals leaked`

测试进程退出时的析构告警，出现在断言 PASS 之后，不改变退出码。记录即可，
不影响验收结论。

### 7.6 8-rank 用例超时

确认节点上至少 8 张 gfx938 空闲；`memcheck` 用例单次最长 1800s，属正常。
可用 `ctest -R <name> --timeout 3600` 单独放宽超时。

### 7.7 `hipErrorNoBinaryForGpu` / `invalid device function`

二进制与运行设备架构不匹配。确认构建时 `GPU_TARGETS=gfx938`，且没有把
gfx936 产物拷到 gfx938 节点运行。

---

## 8. 已知问题（HCU 平台）

### 8.1 8 GiB 窗口 + 8 rank 会复位节点（DTK 驱动缺陷，非 MORI 逻辑问题）

**状态：** 已复现，待 DTK/海光侧修复；MORI 侧无法规避，只能降低窗口大小。

**现象：** `hcu_cco_lsa_memcheck_8rank` 使用 8 GiB 窗口时，节点会**非正常复位**
（重启后 XFS/journal 需要 recovery），或驱动栈直接掉线（`/dev/kfd` 消失、16 张卡
从用户态消失但 `/sys/class/drm` 仍在）。

**复现与二分数据（2026-12-12，单超节点 16 × gfx938）：**

| 配置（8 rank） | 结果 |
| --- | --- |
| 256 MiB × 5 轮 | 通过（25s） |
| 1 GiB × 5 轮 | 通过（25s） |
| 8 GiB × 5 轮 | 通过（40 条进度 = 8 rank × 5 轮） |
| 8 GiB × 20 轮 | **第 2 轮完成、第 3 轮期间节点复位**（仅 16 条进度） |
| 8 GiB × 100 轮（原始默认） | 运行 2 分半无输出，节点复位 |
| 无负载空闲 20+ 分钟 | 不复位 |

**关键判断依据：**

- 同样的 8 GiB × 8 rank，5 轮能过、20 轮在第 2 轮就崩 → 是**概率性竞态**，
  不是"第 N 轮必然失败"。MORI 每轮代码路径完全相同，只有驱动/硬件层的竞态
  才会呈现这种特征。
- 用户态程序无法直接复位整机；现场又是 unclean shutdown（无内核错误日志、
  无 MCE/温度告警），符合"驱动挂死 → BMC 看门狗复位"的链条。
- 小窗口（256 MiB / 1 GiB）稳定通过，说明触发条件集中在**大块 fabric 地址的
  反复 map/unmap**（每轮 8 rank 互相映射约 64 次）。

**规避方法：** 验收 memcheck 用例时使用 1 GiB 及以下窗口：

```bash
--window-bytes 1G --window-iters 100
```

**提交给驱动侧的材料：** 上述二分表格、复现命令、`/var/log/hylog/*`、
`dmesg -T`、以及宿主侧 `ipmitool sel list` 的复位原因。

---

## 9. 本次实测记录（2026-12-12）

| 项目 | 值 |
| --- | --- |
| 主机 | 单超节点，16 × HCU gfx938（`BW1301_LC`） |
| DTK | `DTK_VERSION=dtk2610`，`/opt/dtk`，clang 17.0.0 |
| MPI | Open MPI 5.0.3（`/opt/mpi`） |
| 代码 | `mori-1.2.5-develop` @ `92bdbacb` + harness finalize 修正 |
| 构建目录 | `build-hcu-test`（Release，`GPU_TARGETS=gfx938`） |
| 运行命令 | `ctest -L hcu --output-on-failure` |

结果：**13 条用例中 12 条已验证通过**，剩 `hcu_cco_lsa_memcheck_8rank` 受第 8 节
驱动缺陷阻塞（默认 8 GiB 窗口下会复位节点）。

分项结果：

| 用例 | 结果 | 备注 |
| --- | --- | --- |
| `hcu_cco_fabric_abi` | ✅ 0.21s | |
| `hcu_cco_core_2rank` / `_8rank` | ✅ 8.2s / 17.5s | 修 `MPI_Finalize` 后通过 |
| `hcu_cco_lsa_fabric_2rank` / `_8rank` | ✅ 8.5s / 17.9s | |
| `hcu_cco_fabric_probe_last_error_2rank` | ✅ 8.5s | |
| `hcu_cco_team` | ✅ 0.07s | host-only |
| `hcu_cco_lsa_barrier_2rank` / `_8rank` | ✅ 9.3s / 18.7s | |
| `hcu_cco_lsa_allreduce_2rank` / `_8rank` | ✅ 16.4s / 20.5s | 需把 `perRankVmmSize=0` 改为固定槽位 |
| `hcu_cco_lsa_memcheck_2rank` | ✅ 73.8s | 16 GiB 槽位，8 GiB × 100 轮 |
| `hcu_cco_lsa_memcheck_8rank` | ❌ | 见第 8 节，驱动复位 |

关键输出样例：

```text
PASS: SDK=DTK tokenBytes=256 handleType=0x8 createFlags=3 \
      runtimeGranularity=4096 effectiveGranularity=4194304
=== PASSED (0 failures) ===
[rank 0] PASS: HCU CCO core Fabric/LSA lifecycle
[rank 1] PASS: HCU Fabric LSA lifecycle, barrier and sum allreduce
lsa_memcheck: nranks=8 window=8.00 GiB window_iters=5 devcomm_iters=1 \
              per_rank_vmm=16.00 GiB total_va=128.00 GiB (limit 256.00 GiB)
```
