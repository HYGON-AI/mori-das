# InterNodeV1LLChunkedSync 设计与使用说明

## 概述

`InterNodeV1LLChunkedSync` 是本项目面向 HCU 双机低延迟 MoE 通信场景新增的
MORI-EP 执行路径。它针对 Standard MoE 数据布局、跨节点 RDMA/IPC 传输与
Chunk 同步方式进行优化。

该路径作为独立 kernel type 接入，不替换上游 `InterNodeV1LL`：

```text
EpDispatchCombineKernelType.InterNodeV1LLChunkedSync
```

当前公开的双机正确性和性能数据基于 `gfx936 + SHCA + EP16`，使用
INT8 per-token Dispatch 和 BF16 Combine。

## 设计与数据流

<p align="center">
  <img src="assets/internode_v1_ll_chunked_sync.png"
       alt="原有路径与 InterNodeV1LLChunkedSync 路径对比"
       width="100%">
</p>

图中上半部分表示原有路径：目标 rank 先接收 Token 主序数据，再转换为
Expert 主序布局。下半部分表示 `InterNodeV1LLChunkedSync`：通信数据按目标
消费布局组织，目标端直接获得 `TokenCountPerExpert`、packed Token 和 packed
scale，降低中间布局转换开销。

主要改动包括：

- 将量化、路由元数据打包、RDMA/IPC 传输和 Chunk 同步组织在专属路径内；
- 直接生成 Standard MoE 使用的 Expert 主序 packed buffer；
- 减少 Token 主序中间结果和目标端额外 Convert/拷贝开销；
- 由 `EpDispatchCombineHandle` 管理 ChunkedSync 对称内存及其生命周期；
- 支持单 Chunk、Dispatch overlap 和多 Chunk 回退实现；
- 支持 cached buffer + L2/HDP flush，以及 uncached 可见性模式；
- 通过独立 Python/pybind 入口接入现有 `EpDispatchCombineOp`。

## Standard MoE 输出

ChunkedSync 路径面向 Standard MoE 消费布局，目标端主要输出：

- `standardPackedRecvX`：packed Token；
- `standardPackedRecvScales`：packed scale；
- `standardPackedRecvCount`：各 Expert 接收的 Token 数量；
- `standardPackedRecvSrcInfo`：packed Token 的源信息。

`topk_weight` 可参与源端 staging 或 Combine 路径，但不作为 Standard MoE Dispatch
返回的独立 packed output buffer。

## 可选实现

| 环境变量 | 值 | 行为 |
|---|---:|---|
| `MORI_CHUNKED_SYNC_IMPL` | 未设置或 `0` | 单 Chunk、Dispatch 非 overlap，默认路径 |
|  | `1` | 单 Chunk、Dispatch overlap |
|  | `2` | 多 Chunk 回退实现 |
| `MORI_CHUNKED_SYNC_COMBINE_MODE` | 未设置或 `l2_flush` | cached buffer + L2/HDP flush，默认路径 |
|  | `copy_to_uncached` | 将有效行复制到 uncached mirror |
|  | `uncached` | GEMM 直接写入 uncached Combine buffer |

默认性能数据使用 `MORI_CHUNKED_SYNC_IMPL=0` 和
`MORI_CHUNKED_SYNC_COMBINE_MODE=l2_flush`。仅在实现对照、性能调优或问题诊断时
显式设置这些变量，并确保所有 rank 使用相同取值。

## 构建与运行约束

- MORI-SHMEM 通过 `USE_SHCA=ON` 或 `USE_MLX5=ON` 在编译期选择 RDMA 后端，
  两个选项不能同时启用；
- Standard MoE 接口需要在构建时启用 `ENABLE_STANDARD_MOE_ADAPT`；
- 当前量化路径要求 `chunk_size=32`；
- 所有 rank 必须使用相同的 Token 数、`MAX_NUM_TOKENS`、实现选项和 Combine 模式；
- 当前公开性能数据基于 SHCA，不代表 MLX5 的同口径性能。

完整构建命令参见 [HCU README](../README.md#构建与安装)。

## 性能测试与复现

性能数据、统计口径和双机复现步骤分别见：

- [HCU README 性能测试标准与结果](../README.md#性能测试标准与结果)；
- [HCU 双机 16 卡性能测试复现指南](HCU_BENCHMARK_REPRODUCTION.md)。

## 关键代码

- [`dispatch_combine.hpp`](../include/mori/ops/dispatch_combine/dispatch_combine.hpp)：配置、Buffer 和执行路径定义；
- [`chunked_sync.cpp`](../src/ops/dispatch_combine/chunked_sync.cpp)：ChunkedSync 主机侧调度与调用入口；
- [`hcu_chunked_sync_quant_single.cpp`](../src/ops/dispatch_combine/hcu_chunked_sync_quant_single.cpp)：HCU 量化单 Chunk 实现；
- [`chunked_sync_bindings.cpp`](../src/pybind/chunked_sync_bindings.cpp)：Python/pybind 绑定。
