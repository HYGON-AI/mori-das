# HCU gfx938 CCO/RDMA 验证指南

本目录验证 CCO 的 GPU 发起 RDMA（GDA）路径。源码清单、CTest 名称和 rank 数见 [README](README.md)。本文使用 MLX5，单机回归和双机验证分别记录结果。

## 1. 验收标准

- 单机运行 12 项，11 项使用 2 卡，`gda_signal_ut` 使用 4 卡。检查 `100% tests passed, 0 tests failed out of 12`，并确认 `consume` 子项通过。
- 双机至少各启动一个 rank，确认两端选中预期网卡，`gda_put` 接收数据校验通过。检查 RAIL 时再运行 `gda_defer_doorbell`，确认日志包含 `gda=RAIL` 和各子项结果。
- 检查每个 rank 的退出码和实际参与的 rank 数。出现大写 `SKIP` 时，CTest 将该项标为失败。单机日志中 `gda=skipped (one node)` 表示没有跨机 RAIL peer。

## 2. 环境检查

在目标容器内用 Bash 执行。先确认 DTK、KFD 和可用 GPU 数，检查显存占用。两个测试目录共用同一份构建树。已有 LSA 目录在配置阶段查找 MPI，因此这里也需要安装 MPI 开发包。

```bash
cd mori-1.2.5
git rev-parse --short HEAD
command -v cmake ninja ctest hipcc stdbuf mpicxx
ls -l /dev/kfd /dev/dri/renderD*
rocminfo | grep -E 'Name: +gfx'
rocm-smi --showuse --showmemuse
```

## 3. 配置和编译

以下命令适用于 `/opt/dtk` 和 gfx938。CMake 用 DTK Clang 识别 HIP 工具链，编译 HIP 源文件时由 launcher 调用 `hipcc`。离线环境先将 `GTEST_SRC` 设为含 `CMakeLists.txt` 的 googletest 源码目录，留空时使用项目的 FetchContent 配置。

```bash
build=/tmp/mori-hcu-transport/build
mkdir -p "$build"
cat > "$build/hipcc-launcher" <<'EOF'
#!/usr/bin/env bash
shift
exec /opt/dtk/bin/hipcc "$@"
EOF
chmod +x "$build/hipcc-launcher"
gtest_args=()
if [[ -n "$GTEST_SRC" ]]; then
  gtest_args+=(-DFETCHCONTENT_SOURCE_DIR_GOOGLETEST="$GTEST_SRC")
fi
cmake -G Ninja -S . -B "$build" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=/opt/dtk/llvm/bin/clang \
  -DCMAKE_CXX_COMPILER=/opt/dtk/llvm/bin/clang++ \
  -DCMAKE_HIP_COMPILER=/opt/dtk/llvm/bin/clang++ \
  -DCMAKE_HIP_COMPILER_ROCM_ROOT=/opt/dtk \
  -DCMAKE_HIP_COMPILER_LAUNCHER="$build/hipcc-launcher" \
  -DCMAKE_HIP_FLAGS_RELEASE=-O3 -DMORI_ROCM_PATH=/opt/dtk \
  -DCMAKE_PREFIX_PATH='/opt/dtk;/opt/dtk/hip;/opt/hyhal' \
  -DGPU_TARGETS=gfx938 -DCMAKE_HIP_ARCHITECTURES=gfx938 \
  -DBUILD_TESTS=ON -DBUILD_CCO=ON -DBUILD_CCO_SDMA=ON \
  -DWITH_MPI=OFF -DMORI_USE_LIBFABRIC=OFF \
  -DBUILD_BENCHMARK=OFF -DBUILD_EXAMPLES=OFF -DBUILD_SHMEM=OFF \
  -DBUILD_COLLECTIVE=OFF -DBUILD_IO=OFF -DBUILD_METRICS=OFF \
  -DBUILD_OPS=OFF -DBUILD_OPS_DEVICE=OFF -DBUILD_PYBINDS=OFF \
  -DBUILD_UMBP=OFF -DBUILD_XLA_FFI_OPS=OFF "${gtest_args[@]}"
cmake --build "$build" --target hcu_cco_rdma -j 12
bin="$build/hcu_test/cco-rdma"
ctest --test-dir "$bin" -N
```

顶层 CMake 识别出 `MORI_USE_DTK=1` 并启用 `BUILD_TESTS` 后才会进入 `hcu_test`。若找不到目标，先检查配置输出中的 `Mori ROCm path` 和 `GPU_TARGETS`。使用 `--test-dir` 将执行范围限定在当前目录。每项超时 300 秒，CTest 串行运行并通过 `stdbuf -oL` 保留子进程输出。

## 4. 单机回归

### 4.1 选择网卡

以下为 Node26 的示例。`MORI_SOCKET_IFNAME` 用于交换启动信息，`MORI_RDMA_DEVICES` 和 `MORI_IB_GID_INDEX` 选择 RDMA 设备与端口 GID。先核对容器中的网口、端口状态和 GID，再替换示例值。

```bash
ibdev2netdev
ibv_devinfo -d mlx5_2
show_gids | grep mlx5_2
ulimit -l
export MORI_SOCKET_IFNAME=ens14f0
export MORI_RDMA_DEVICES=mlx5_2 MORI_IB_GID_INDEX=3
export MORI_DISABLE_TOPO=1 MORI_GLOBAL_LOG_LEVEL=INFO
export CCO_GDR_CAPABLE=1 MORI_ENABLE_SDMA=0
unset MORI_CCO_SKIP_GDA_FULL
```

`MORI_DISABLE_TOPO=1` 配合指定网卡复现本次环境。验证 PCI 拓扑自动选卡时移除该设置和固定网卡设置。`MORI_CCO_SKIP_GDA_FULL` 只检查变量是否存在，设置成 `0` 也会跳过 FULL。

### 4.2 先测 put，再跑全套

```bash
ctest --test-dir "$bin" -R '^hcu_cco_gda_put_2rank$' -V --no-tests=error
set -o pipefail
ctest --test-dir "$bin" -j1 --no-tests=error -V 2>&1 | tee "$build/rdma.log"
```

单测也可以直接传入 rank 数。`gda_modes` 在一个进程中启动多个线程，其余本机用例由父进程 fork。`--unit-only` 只覆盖 SQ 索引计算，完整的 `wraparound` 还会验证端到端写入。

```bash
MORI_GLOBAL_LOG_LEVEL=TRACE stdbuf -oL "$bin/test_hcu_gda_put" 2
stdbuf -oL "$bin/test_hcu_gda_signal_ut" 4
stdbuf -oL "$bin/test_hcu_gda_wraparound" --unit-only
```

## 5. 双机验证

两端分别完成第 2、3 和 4.1 节。两台主机使用同一份源码，各自在容器内构建。两端的 `/tmp` 可以独立，UID 文件必须对双方可读。以下示例将 Node22 作为 rank 0，Node26 作为 rank 1。每轮生成一份新 UID，避免读到上一轮的地址和端口。

**Node22** 生成 UID。记录打印的完整文件名。参数 `0` 保留命令行的端口位置，`ccoGetUniqueId` 自动选择端口。

```bash
exe="$bin/test_hcu_gda_put"
uid_dir=$(mktemp -d cco-uid.XXXXXX)
uid_file="$uid_dir/uid"
"$exe" --gen-uid "$MORI_SOCKET_IFNAME" 0 "$uid_file"
realpath "$uid_file"
```

**Node26** 将下方路径替换为上一步打印的实际路径，确认两个容器可读取相同的文件。

```bash
exe="$bin/test_hcu_gda_put"
uid_file=cco-uid.XXXXXX/uid
test -s "$uid_file"
```

两个终端先准备好命令，先启动 Node22，再立即启动 Node26。两端脚本均以全局 rank 对可见设备数取模选择 GPU，可用 `HIP_VISIBLE_DEVICES=0` 将各自限制在本机 GPU 0。

```bash
# Node22
HIP_VISIBLE_DEVICES=0 timeout 300s stdbuf -oL "$exe" --rank 0 --world 2 --uid-file "$uid_file"
```

```bash
# Node26
HIP_VISIBLE_DEVICES=0 timeout 300s stdbuf -oL "$exe" --rank 1 --world 2 --uid-file "$uid_file"
```

检查 RAIL 时，两端将 `exe` 都改为 `$bin/test_hcu_gda_defer_doorbell`，重新生成并共享 UID，然后重复双机启动。检查多进程 QP 数时使用 `test_hcu_multiprocess`。双机 4 rank 可令 Node22 启动 rank 0、1，Node26 启动 rank 2、3，每端可见设备设为 `0,1`，四个进程共享同一份新 UID 和 `--world 4`。`gda_modes` 仅支持单机线程模式。

## 6. 通过标志与排查

| 观察点 | 判断方法 |
| --- | --- |
| 汇总 | fork 入口打印 `2/2 PASSED` 或 `4/4 PASSED`，`gda_modes` 打印 `2 passed, 0 failed`。双机独立进程检查两端的 `PASSED` 和退出码 |
| 数据 | `gda_put` 中接收端 rank 的第 src 个槽位应为 `src * 1000 + rank * 100 + i`，跳过自身。出现首个 mismatch 时记录 src、索引和实际值 |
| MR 注册 | `rdma=true fabric=true` 表示启用了 RDMA 且 CCO 选择了 Fabric。检查零基址时在 TRACE 日志中查找 `RegisterRdmaMemoryRegionIova0` 和 `iova:0`。该路径使用 `ibv_reg_mr_iova2`，WQE 以窗口偏移寻址 |
| 初始化超时 | 核对 rank、world、UID、接口互通和对端启动时间。出现 `gdaConnType collapsed to NONE` 时检查网卡、GID 和 peer 掩码 |
| SQ 或门铃 | `defer_doorbell` 输出 `SKIP (SQ ...)` 时记录 SQ 深度。比较 `probe`、`flush`、`overflow`、`ordered`；HDP 刷新位于 DBR 更新和 MLX5 doorbell 写入之间 |
| 多进程异常 | 若回溯落在 `hipMemcpy(peerVa, D2H)` 或 `VMemoryPtrInfo`，保留两端 HYHAL/HSA 版本、LSA 大小和回溯，分别比较每机 1 与 2 个 rank |

## 7. 结果记录

记录提交号、工作区差异、DTK/HYHAL 版本、网卡和 GID、每机 rank 数、CTest 汇总及首个失败子项。保留 `$build/rdma.log` 和两端单独的日志。

gfx938、`mlx5_2`、GID 3，单机 CTest 12/12 通过。`gda_signal_ut` 的 `consume` 已执行。双机 RAIL 需要按第 5 节另行验收。
