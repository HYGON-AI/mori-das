# MORI0.1

本项目基于 [ROCm/MORI 的 `v0.1.0` Tag](https://github.com/ROCm/mori/tree/v0.1.0) 进行 Hygon HCU 平台适配，
支持天龙 SHCA 与 Mellanox MLX5 双 RDMA 后端，补充构建工具链、
RDMA Provider、MORI-SHMEM/IBGDA 通信能力和 MORI-EP 专属执行路径，并提供双机
16 卡正确性与性能测试工具。

项目继续遵循上游 MORI 的模块化设计和 [MIT License](LICENSE)。本分支不是一个
与 MORI 无关的重新实现；上游通用能力持续保留，HCU/RDMA 相关修改以 Provider、
条件编译选项和独立 kernel type 接入，便于后续与上游版本同步。

## MORI-EP 跨节点 低延迟性能概览

测试环境为双机 16 卡 `gfx936 + SHCA + EP16`，采用 INT8 per-token Dispatch、
BF16 Combine 和 Graph50×3 测量协议（模拟实际模型 cuda_graph 执行）。以下为 128 tokens/rank 的端到端结果,其余详细对比结果及测试标准见下文：

| 模型配置（hidden / top-k / experts） | DeepEP E2E | MORI E2E | MORI 加速比 |
|---|---:|---:|---:|
| 7168 / 8 / 256 | 510.32 ± 0.54 µs | **480.04 ± 1.00 µs** | **1.063×** |
| 4096 / 6 / 256 | 316.52 ± 0.59 µs | **300.05 ± 0.40 µs** | **1.055×** |

MORI `InterNodeV1LLChunkedSync` 独立三轮测试中，128 tokens/rank 的 E2E 时延为
**496.25 ± 4.02 µs**，逻辑带宽为 **44.87 ± 0.36 GB/s**。

> 注：该性能数据取 最慢 Rank Dispatch+Combine cuda_graph  时间，且后续基于 MORI1.2.5 继续性能优化

## 主要特性

- 支持 HCU `gfx936`、`gfx938`、`gfx946` 构建目标；
- 支持 SHCA 与 MLX5 双 RDMA 后端；
- 新增天龙 SHCA Host/Device RDMA Provider，并完成 MLX5 的 HCU 兼容修正；
- 适配 MORI-SHMEM 的 SHCA/MLX5 GPU-initiated RDMA/IBGDA 路径；
- 适配 MORI-EP 单节点 Dispatch/Combine；
- 适配 MORI-EP 双节点 Dispatch/Combine；
- 提供 Standard MoE 风格的 Python/C++ Dispatch/Combine 接口；
- 新增 HCU 专属 `InterNodeV1LLChunkedSync` 独立执行路径；
- 支持 BF16 Dispatch，以及 INT8/FP8 量化 Dispatch；
- 支持 INT8 per-token Dispatch、BF16 Combine 的双机 EP16 场景；
- 提供 MORI 单独调优测试，以及与 DeepEP 对齐输入和计时口径的对比测试。
- 支持 HCU 与 SHCA、MLX5 的拓扑适配；

## 与上游 MORI 的关系

- 上游项目：[ROCm/MORI](https://github.com/ROCm/mori)
- 上游基线：[v0.1.0](https://github.com/ROCm/mori/tree/v0.1.0)，Commit [`13ec475cf7503453bf2e236799b57e0b6c3429e8`](https://github.com/ROCm/mori/commit/13ec475cf7503453bf2e236799b57e0b6c3429e8)
- Modified by Hygon Information Technology Co., Ltd.
- 第三方组件和引入源码的来源及许可证见 [第三方声明](THIRD_PARTY_NOTICES.md)。

本项目基于上游 MORI 进行 HCU 平台适配与专项优化，保留 Application、MORI-SHMEM、
MORI-EP、MORI-IO 和 Python API 等主体结构，并新增以下能力：

- HCU 构建目标以及 DTK/HIP 工具链适配；
- HCU 数据类型、设备链接、内存模型和同步语义适配；
- MLX5、天龙 SHCA 两类 RDMA 后端支持；
- HCU `InterNodeV1LLChunkedSync` 独立执行路径；
- 面向双机 16 卡低延迟 MoE 通信场景的测试与性能优化。

### HYGON Contributions to MORI

Copyright (c) 2026 Hygon Information Technology Co., Ltd.

HYGON contributed the following changes to the ROCm/MORI v0.1.0 baseline:

- HCU-specific CMake build and packaging adaptation:
  - CMakeLists.txt: HIP/DTK configuration, HIP FP4 detection, and RDMA backend selection.
  - examples/CMakeLists.txt: device linking for the HCU dispatch/combine example.
  - src/application/CMakeLists.txt: SHCA/MLX5 provider integration, SDMA capability detection, and embedding the GPU-NIC topology probe.
  - src/io/CMakeLists.txt and src/shmem/CMakeLists.txt: shared RDMA dependencies and HIP build integration.
  - src/ops/CMakeLists.txt and src/pybind/CMakeLists.txt: registration of HCU ChunkedSync kernels and Python bindings.
  - tests/cpp/CMakeLists.txt: registration of the GPU-NIC mapping test.
- HYGON-authored SHCA RDMA backend for HCU, introduced in this branch. This includes the host provider, GPU-side RDMA primitives, and integration with MORI's RDMA and SHMEM layers.
- HYGON-authored automatic GPU-NIC topology selection for HCU, including NIC mapping, topology configuration, the ahead-of-time build and embedding of the topology probe, and mapping tests.
- HCU InterNodeV1LLChunkedSync dispatch/combine optimizations based on MORI's InterNodeV1LL implementation, including BF16 and single-chunk and multi-chunk quantized paths, and their Python bindings.
- HCU ChunkedSync quantization helpers rewritten with reference to DeepEP's scaling and packing code.
- HCU EP16 validation and comparison benchmark launchers.

## MORI 0.1 已适配组件

| 官方组件 | 上游定位 | HCU 适配进度 |
|---|---|---|
| MORI-EP | MoE Expert Parallel Dispatch/Combine 通信库 | 支持 `InterNodeV1LL`、`IntraNode` 的 HCU 运行，并新增 HCU 专属 `InterNodeV1LLChunkedSync` 执行路径 |
| MORI-SHMEM | 提供 OpenSHMEM 风格接口及 GPU-initiated RDMA 通信能力 | 支持基于天龙 SHCA 和 MLX5 两类 RDMA 后端的 IBGDA 通信 |
| MORI-IO | 面向 KV Cache 传输的点对点通信库 | HCU 平台已有完成适配的 Mooncake 库提供同类能力，因此本项目暂不适配 MORI-IO |
| MORI-CCL | 面向低延迟及定制场景的集合通信库 | 计划后续基于 MORI 1.2.5 版本开展 HCU 适配 |

> **说明：** MORI-SHMEM 支持天龙 SHCA 和 MLX5 两类 RDMA 后端。当前构建通过
> `USE_SHCA=ON` 或 `USE_MLX5=ON` 在编译期选择其中一个后端，两个选项不能同时启用。
> 本文双机测试及性能数据均基于 SHCA 后端。

## MORI 1.2.5 适配与开源进度

后续工作将基于 MORI 1.2.5 开展，当前规划及进度如下：

| 方向 | 适配与优化内容 | 当前进度 |
|---|---|---|
| MORI-CCO LSA | 适配 MORI-CCO LSA 路径 | 已完成，待开源 |
| 超节点 IntraNode | 开发面向超节点场景的 IntraNode HCU 优化实现 | 已实现，待开源 |
| MORI-CCO SDMA | 适配 MORI-CCO SDMA 路径 | 适配中 |
| IBGDA | 适配 MORI-CCO 与 MORI-SHMEM 的 IBGDA 路径 | 适配中 |
| EPv1 / EPv2 | 基于上述基础能力，开展 EPv1 和 EPv2 相关算子的 HCU 适配与性能优化 | 后续开展 |

> **说明：** “已完成，待开源”表示相关实现已完成内部开发，但尚未纳入
> 当前公开代码基线；相关功能、接口和性能数据以后续实际开源版本为准。

## HCU 专属执行路径

本项目新增 HCU 专属 `InterNodeV1LLChunkedSync` 执行路径，面向双机低延迟
MoE Dispatch/Combine 场景优化。该路径作为独立 kernel type 接入，不替换上游
`InterNodeV1LL`。

设计、数据布局、可选实现和调优参数见
[InterNodeV1LLChunkedSync 设计与使用说明](hcu_docs/INTER_NODE_V1_LL_CHUNKED_SYNC.md)；
测试标准和性能数据见本文后续章节。

## 支持范围

### HCU 架构支持

| 架构 | 构建支持 | 验证状态 |
|---|---|---|
| `gfx936` | 已支持 | 已完成双机 16 卡正确性和性能验证 |
| `gfx938` | 已支持 | 已完成运行验证，本文暂不发布同口径性能数据 |
| `gfx946` | 已支持 | 尚未完成运行验证 |

### 数据类型支持

| 阶段 | 支持的数据类型 | 当前验证状态 |
|---|---|---|
| Dispatch | BF16 | 正确性路径可用，本文不发布性能数据 |
| Dispatch | INT8 per-token | 已完成双机正确性和性能验证 |
| Dispatch | FP8 | 本文不发布性能数据 |
| Combine | BF16 | 已完成双机正确性和性能验证 |

## 构建与安装

### 前置条件

- Linux x86_64；
- Python 3.10 或以上；
- CMake 3.19 或以上；
- HCU DTK/HIP 工具链；
- 与 DTK 匹配的 PyTorch；
- SHCA 或 MLX5 对应的用户态驱动、头文件和运行库；
- 双机测试时需要可用的 Gloo/NCCL 控制面和 `/root/topo.config`。

### 获取源码

从本项目的 HCU 适配仓库获取源码并下载依赖的子模块

### 只编译 gfx936，并启用 Standard MoE

MORI 当前每个 wheel 选择一个 RDMA Provider。

SHCA 构建：

```bash
cd /path/to/mori

export MORI_GPU_ARCHS=gfx936
export USE_SHCA=ON
export USE_MLX5=OFF
export ENABLE_STANDARD_MOE_ADAPT=ON
export MORI_PYBUILD_DIR=build-standard-moe-shca

python3 setup.py bdist_wheel --dist-dir dist-standard-moe-shca
```

MLX5 构建：

```bash
cd /path/to/mori

export MORI_GPU_ARCHS=gfx936
export USE_SHCA=OFF
export USE_MLX5=ON
export ENABLE_STANDARD_MOE_ADAPT=ON
export MORI_PYBUILD_DIR=build-standard-moe-mlx5

python3 setup.py bdist_wheel --dist-dir dist-standard-moe-mlx5
```

关键构建变量：

| 变量 | 建议值 | 说明 |
|---|---|---|
| `MORI_GPU_ARCHS` | `gfx936` | 只生成 gfx936 目标代码 |
| `USE_SHCA` | SHCA 构建为 `ON` | 编译天龙 SHCA Provider，当前默认值为 ON |
| `USE_MLX5` | MLX5 构建为 `ON` | 编译 Mellanox MLX5 Provider；与 `USE_SHCA` 互斥 |
| `ENABLE_STANDARD_MOE_ADAPT` | `ON` | 编译 Standard MoE 和 ChunkedSync 路径 |
| `MORI_PYBUILD_DIR` | 使用后端独立目录 | 避免 SHCA 与 MLX5 构建产物相互覆盖 |
| `CMAKE_BUILD_TYPE` | `Release` | 性能构建 |

安装 wheel：

```bash
python3 -m pip install --force-reinstall --no-deps /path/to/mori-*.whl
```

双节点必须安装同一 wheel。建议安装前后记录 wheel SHA256：

```bash
sha256sum /path/to/mori-*.whl
```

## 运行环境

两个后端共用：

```bash
export HSA_USE_SVM=0
export HSA_FORCE_FINE_GRAIN_PCIE=1
```

SHCA：

```bash
export MORI_SHCA_DOORBELL_MODE=1
export MORI_RDMA_DEVICES=shca_0,shca_1,shca_2,shca_3
```

MLX5：

```bash
unset MORI_SHCA_DOORBELL_MODE
export MORI_RDMA_DEVICES=mlx5_0,mlx5_1  # 按实际设备名和拓扑调整
```

使用默认 ChunkedSync 路径时，不需要设置下面两个变量：

```bash
unset MORI_CHUNKED_SYNC_IMPL
unset MORI_CHUNKED_SYNC_COMBINE_MODE
```

只有在做实现对照或问题诊断时才显式设置，并保证所有 rank 的取值一致。

## 性能测试标准与结果

### 测试基线

| 项目 | 配置 |
|---|---|
| 测试日期 | 2026-12-10 |
| 节点 | 2 个计算节点 |
| HCU | 每节点 8 张 HCU，`gfx936`，共 16 rank |
| 网卡 | 每节点 4 个天龙 SHCA 设备 |
| 拓扑 | 每节点使用一致的 `topo.config` |
| EP | EP16 |
| 专家数 | 256 |
| Dispatch / Combine | INT8 per-token / BF16 |
| MORI kernel | `InterNodeV1LLChunkedSync` |
| MORI 默认实现 | 单 Chunk、Dispatch 非 overlap、Combine `l2_flush` |
| Python | CPython 3.10 |
| MORI 版本 | `0.1.dev251+g26e02784d`，commit `26e02784d82825f42f8fa26666559aa9f49f239d` |
| DeepEP 对比包 | `deep_ep_shca 1.1.1+das.opt1.dtk2604` |
| DeepEP 源码基线 | commit `29cb937d91b278043b686b5f0c6dff848d5998c7` |

本节全部实测数据来自 SHCA 环境，未提供 MLX5 的同口径对比数据。

### 测试标准

| 测试类别 | 测试目标 | 计时方式 | 集群统计 | 重复方式 |
|---|---|---|---|---|
| MORI ChunkedSync 独立测试 | 默认路径的 E2E、Dispatch、Combine 和逻辑带宽 | 50 次预热 + 50 次 GPU event 测量，丢弃第一个样本；分阶段数据来自独立 profiler | 每轮取 16 rank 最慢值 | 3 次独立进程启动，报告 `mean ± sample std` |
| DeepEP/MORI 对齐对比 | 完整 Dispatch+Combine 端到端时延 | 50 组 D+C 捕获为一张 GPU Graph，每次总时长除以 50 | 每次 replay 取 16 rank 最慢值 | 同一进程内 replay 3 次，报告 `mean ± sample std` |

两类测试使用不同的重复和计时协议，数值不应直接交叉对比。所有正式数据均要求：

- 测试前两节点 16 张 HCU 无显存占用且利用率为 0；
- 两节点进程均退出 0，rank 完整且正确性检查通过；
- 对比测试中 DeepEP/MORI 的 input、routing 和 weights SHA256 一致；
- 取集群最慢 rank，不使用最快 rank 或 16 rank 简单平均作为对外时延。

### MORI ChunkedSync 独立测试数据

配置：128 tokens/rank、hidden=7168、top-k=8、experts=256、EP16，使用
`InterNodeV1LLChunkedSync` 默认实现、INT8 per-token Dispatch 和 BF16 Combine。
表中为 3 次独立启动的最慢 rank 结果。

| 指标 | 时延 | 逻辑带宽 |
|---|---:|---:|
| Dispatch | **220.38 ± 5.14 µs** | 34.43 ± 0.80 GB/s |
| Combine | **319.89 ± 4.00 µs** | 45.90 ± 0.57 GB/s |
| E2E Dispatch + Combine | **496.25 ± 4.02 µs** | 44.87 ± 0.36 GB/s |

Dispatch/Combine 来自单独的逐 kernel profiler，E2E 来自 GPU event 测量，两者不能直接
相加。带宽是按通信 payload 字节模型计算的 logical bandwidth，不是 NIC 物理带宽
或实测 RDMA 线速。

本文统一采用以下逻辑字节口径，以便与现有 MoE 通信测试结果对比：

```text
Dispatch bytes = tokens × top-k × (hidden + hidden / 128 × 4 + 16)
Combine bytes  = tokens × top-k × hidden × 2
E2E bytes      = Dispatch bytes + Combine bytes
Logical BW     = bytes / latency
```

其中 Dispatch 按 1 byte 量化 payload、每 128 个 hidden 元素 4 bytes scale
以及每次路由 16 bytes 元数据计算；Combine 按 BF16 payload 计算。该公式是
本项目的 algorithmic/logical bandwidth 统计标准，不用于推导实际网卡
传输字节数、协议开销或 RDMA 物理带宽。

### 与 DeepEP 的端到端对比

对比采用相同输入、routing、weights、INT8 per-token 和 BF16 Combine。每个 token
配置将 50 组完整 Dispatch+Combine 捕获到一张 GPU Graph，正式 replay 3 次；每次
Graph 总时长除以 50，再取 16 rank 最大值。表中为 3 个集群临界路径样本的
`mean ± sample std`。加速比为 `DeepEP / MORI`，大于 1 表示 MORI 更快。

#### 对比接口

| 实现 | Dispatch | Combine | 关键配置 |
|---|---|---|---|
| DeepEP | `Buffer.low_latency_dispatch` | `Buffer.low_latency_combine` | `low_latency_mode=True`、`enable_combine_overlap=False`、`allow_mnnvl=False`、INT8 per-token（`quant_type=1`、`quant_group_size=0`）、`async_finish=False`、`return_recv_hook=False` |
| MORI | `EpDispatchCombineOp.dispatch_standard_moe` | `EpDispatchCombineOp.combine_standard_moe` | `InterNodeV1LLChunkedSync`、`dispatch_quant_type=int8`、`chunk_size=32`、`combine_zero_copy=False` |

DeepEP 和 MORI 均使用同一组 input、routing 和 weights；DeepEP 测试未启用异步完成
或 receive hook。

#### 运行环境变量

| 范围 | 关键配置 |
|---|---|
| 共用 | `HSA_USE_SVM=0`、`HSA_FORCE_FINE_GRAIN_PCIE=1`、`NCCL_IB_DISABLE=1` |
| DeepEP | 启用分层低延迟优化和 SHCA GDA；`ROCSHMEM_GDR_DISABLE_XDP=1`、`DEEPEP_ENABLE_LL_LAYERED_OPT=1`、`DEEPEP_LL_LAYERED_OPT_TOKEN_NUMS_THRESHOLD=0` |
| MORI | `MORI_SHCA_DOORBELL_MODE=1`、`MORI_CHUNKED_SYNC_IMPL=0`、`MORI_CHUNKED_SYNC_COMBINE_MODE=l2_flush`、`MORI_EP_LAUNCH_CONFIG_MODE=MANUAL` |

完整环境变量和节点启动命令见 [HCU 双机 16 卡性能测试复现指南](hcu_docs/HCU_BENCHMARK_REPRODUCTION.md)。
本文 DeepEP/MORI 数值均使用 SHCA，不是 MLX5 对比。

#### hidden=7168、top-k=8、experts=256

| tokens/rank | DeepEP | MORI | MORI 加速比 |
|---:|---:|---:|---:|
| 1 | 88.46 ± 0.25 µs | 88.67 ± 0.42 µs | 0.998× |
| 16 | 130.91 ± 0.28 µs | 124.52 ± 0.70 µs | 1.051× |
| 32 | 188.39 ± 0.32 µs | 169.48 ± 0.62 µs | 1.112× |
| 64 | 310.66 ± 0.53 µs | 274.29 ± 2.19 µs | 1.133× |
| 128 | 510.32 ± 0.54 µs | 480.04 ± 1.00 µs | 1.063× |

1 token 基本持平；16～128 token 下 MORI 快约 5.1%～13.3%。

#### hidden=4096、top-k=6、experts=256

| tokens/rank | DeepEP | MORI | MORI 加速比 |
|---:|---:|---:|---:|
| 1 | 80.27 ± 0.57 µs | 73.25 ± 0.42 µs | 1.096× |
| 16 | 105.34 ± 1.01 µs | 92.91 ± 0.09 µs | 1.134× |
| 32 | 131.49 ± 0.54 µs | 116.04 ± 0.68 µs | 1.133× |
| 64 | 194.74 ± 0.41 µs | 178.52 ± 0.58 µs | 1.091× |
| 128 | 316.52 ± 0.59 µs | 300.05 ± 0.40 µs | 1.055× |

该 size 下 MORI 快约 5.5%～13.4%。这里的 `±` 来自同一进程生命周期内的 3 次
Graph replay，不是 3 次独立进程启动。

两类测试的安装、环境变量、双节点命令、汇总检查和结果归档步骤见
[HCU 双机 16 卡性能测试复现指南](hcu_docs/HCU_BENCHMARK_REPRODUCTION.md)。

## 许可证

本项目沿用上游 MORI 的 [MIT License](LICENSE)。使用、修改和分发时应保留原始
版权与许可声明，并在发行说明中明确本分支包含 HCU 双 RDMA 后端适配与专属优化。
