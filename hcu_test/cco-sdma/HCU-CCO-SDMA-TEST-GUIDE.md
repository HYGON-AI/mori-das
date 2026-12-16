# HCU gfx938 CCO/SDMA 验证指南

本目录验证单机内 CCO 对称窗口上的 SDMA 数据搬运、完成信号与队列同步。用例清单和 CTest 名称见 [README](README.md)。2 卡用于快速检查，8 卡用于验证多 peer 和队列资源。

## 1. 验收标准

- 11 个程序各运行 2 rank、8 rank，完整结果应为 `100% tests passed, 0 tests failed out of 22`。只跑 2 卡时应为 11 项。
- 逐项确认 `2/2 PASSED` 或 `8/8 PASSED`。若程序打印 `SKIP`，即使退出码为 0，CTest 也会判为失败。
- 两个二维拷贝程序分别检查 7 和 10 个子项。检查矩形内的数据、矩形外的哨兵值和带信号用例的计数。

## 2. 环境检查

在目标容器内用 Bash 执行。先确认 DTK、KFD 和可用 GPU 数，检查显存占用。两个测试目录共用同一份构建树。已有 LSA 目录在配置阶段查找 MPI，因此这里也需要安装 MPI 开发包。

```bash
cd github_project/mori-1.2.5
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
cmake --build "$build" --target hcu_cco_sdma -j 12
bin="$build/hcu_test/cco-sdma"
ctest --test-dir "$bin" -N
```

顶层 CMake 识别出 `MORI_USE_DTK=1` 并启用 `BUILD_TESTS` 后才会进入 `hcu_test`。若找不到目标，先检查配置输出中的 `Mori ROCm path` 和 `GPU_TARGETS`。使用 `--test-dir` 将执行范围限定在当前目录。每项超时 300 秒，CTest 串行运行并通过 `stdbuf -oL` 保留子进程输出。

## 4. 启动与复测

### 4.1 设置单机环境

`BUILD_CCO_SDMA=ON` 负责构建 SDMA 路径和注册本目录测试。`MORI_ENABLE_SDMA=1` 负责在运行时使能 SDMA。CTest 会设置此变量，直接运行二进制时需要手工导出。

```bash
export MORI_ENABLE_SDMA=1 MORI_SOCKET_IFNAME=lo
export MORI_GLOBAL_LOG_LEVEL=INFO
# Node26 上复现本次测试的设备选择，其他机器按实际网卡修改
export MORI_RDMA_DEVICES=mlx5_2 MORI_IB_GID_INDEX=3 MORI_DISABLE_TOPO=1
```

`lo` 提供本机进程间的 bootstrap。Mori 创建通信上下文时可能在日志中输出 RDMA 设备名。判断数据路径时查看测试内核中的 `ccoSdma` 调用、队列数和数据校验结果。每个 rank 应位于同一台主机，且能访问 LSA peer 映射。

### 4.2 CTest 命令

```bash
# 2 卡基础 put
ctest --test-dir "$bin" -R '^hcu_cco_sdma_put_2rank$' -V --no-tests=error

# 2 卡全套，11 项
ctest --test-dir "$bin" -R '_2rank$' -j1 --output-on-failure --no-tests=error

# 只测 2 卡和 8 卡 Put2D / Put2D Shapes，共 4 项
ctest --test-dir "$bin" -R '^hcu_cco_sdma_put2d(_shapes)?_[28]rank$' -j1 -V --no-tests=error

# 完整回归，22 项
set -o pipefail
ctest --test-dir "$bin" -j1 --no-tests=error -V 2>&1 | tee "$build/sdma.log"
```

### 4.3 手工执行

普通用例接收位置参数作为 rank 数。`put_mt` 在一个进程内每卡启动一个主机线程。`hip_dev_assign` 使用独立选项，CTest 默认每个进程只看到一个设备。最后一个例子测试所有进程共享同一份可见设备列表的模式。

```bash
stdbuf -oL "$bin/test_hcu_sdma_put" 2
stdbuf -oL "$bin/test_hcu_sdma_put_mt" 2
stdbuf -oL "$bin/test_hcu_sdma_put2d" 8
stdbuf -oL "$bin/test_hcu_sdma_put2d_shapes" 8
stdbuf -oL "$bin/test_hcu_sdma_hip_dev_assign" --n_processes 8 --n_local_devices 1
stdbuf -oL "$bin/test_hcu_sdma_hip_dev_assign" --n_processes 2 --visible_devices 0,1 --torch_style
```

## 5. 用例与通过标志

| 用例 | 检查内容 |
| --- | --- |
| `put`、`get` | 对发送方 s、接收方 r，接收槽位元素 i 应等于 `s * 1000 + r * 100 + i`。检查 `quiet()` 返回后的数据 |
| `block`、`warp_issue`、`edge` | 检查 block 协作、多 lane 竞争同一队列、混合队列、环形队列回绕和零字节传输 |
| `put_mt`、`hip_dev_assign` | 检查多线程和多进程设备分配，核对实际 rank 数和 GPU 选择 |
| `signal`、`wait_broadcast` | 检查本地及远端信号、等待与广播。`wait_broadcast` 请求每个 peer 8 条队列，并在 3 个及以上 rank 时覆盖两个远端目标 |
| `put2d` | `thread`、`block_wide`、`warp_batch`、`mixed_queues`、`get2d`、`aggregate`、`ring_wrap` 均为 PASS |
| `put2d_shapes` | `align_A`、`align_B`、`align_C`、`e4_misal`、`wide_x`、`xz_rows`、`tall_y`、`wide_e4`、`batch`、`wide_sig` 均为 PASS |

### 5.1 定位二维拷贝问题

`include/mori/cco/cco.hpp` 在编译 gfx936 或 gfx938 时选择 `CCO_SDMA_PKT_COPY_LINEAR_RECT_HCU`。`LINEAR_SUB_WINDOW` 使用 `sub_op=4`，包长 13 DWORD（52 字节），占用 64 字节队列槽位。检查分片时先用选定的元素大小换算宽度与 pitch，再看字段上限。

- X、Y 各 14 位，单片宽度最多 16384 个元素。`wide_x` 检查 70001 字节宽度，`tall_y` 检查 70000 行。
- 常规 pitch 上限为 2^19 个元素。超过后可用 28 位 slice pitch 和 11 位 Z 维推进各行。超过 slice pitch 上限时按单行分片。`xz_rows` 的 pitch 为 70003 和 69999 字节，在 HCU 上仍可用普通 pitch 表示。
- `batch` 和 `wide_sig` 检查分片后的信号计数。额外分片只搬运数据，最终片按批次发送信号。若数据正确但计数偏大，检查是否对中间片重复发出了信号。

## 6. 常见问题

| 现象 | 排查步骤 |
| --- | --- |
| `No tests were found` | 检查 `BUILD_CCO_SDMA`、`BUILD_TESTS`、`BUILD_CCO`、DTK 路径和 `--test-dir` |
| `SKIP — no SDMA queues` | 确认 `MORI_ENABLE_SDMA=1`，检查同机 peer 的 `canSDMA`、KFD node ID 和 `ccoDevCommCreate` 的请求队列数 |
| `hsaKmtCreateQueueExt` 失败 | 记录驱动版本、设备占用和 KFD 资源，先单独跑 `put_2rank`，再比较 `wait_broadcast` 的 2 卡与 8 卡结果。Node22 曾在该用例的建队阶段失败 |
| 看到的 rank 数较少 | fork 入口会按检测到的设备数收缩 rank 数。检查 KFD 拓扑、容器设备权限和可见设备列表 |
| 二维拷贝校验失败 | 保存首个错误的子项、rank、源槽位、行列、实际值和期望值。区分矩形内错值、矩形外被覆盖和信号计数错误 |

## 7. 结果记录

记录提交号、工作区差异、DTK/HYHAL 版本、GPU 数、首个失败子项和 CTest 汇总，保留 `$build/sdma.log`。

gfx938，2 卡 11/11、8 卡 11/11 通过。两种规模均完成全部 17 个二维拷贝子项。gfx936 硬件验证待执行。
