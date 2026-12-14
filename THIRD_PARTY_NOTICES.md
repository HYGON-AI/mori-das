# 第三方声明 / Third-Party Notices

本清单记录 `mori-0.1-develop` 的第三方子模块和引入源码。各组件的许可和版权以所列许可文件和源码声明为准。

## Git 子模块

下列固定提交沿用 ROCm/MORI `v0.1.0`。本分支未修改这些子模块的版本。

| 组件 | 仓库内路径 | 固定 Commit | 许可证和版权声明 |
| --- | --- | --- | --- |
| [msgpack-c](https://github.com/msgpack/msgpack-c) | `3rdparty/msgpack-c` | `9b801f087ab7434f2ab1ab3c0f48a966c19d3b70` | BSL-1.0。版权归属见 [COPYING](https://github.com/msgpack/msgpack-c/blob/9b801f087ab7434f2ab1ab3c0f48a966c19d3b70/COPYING)，随附的 Boost Predef 和 Boost Preprocessor 见 [NOTICE](https://github.com/msgpack/msgpack-c/blob/9b801f087ab7434f2ab1ab3c0f48a966c19d3b70/NOTICE)。[许可原文](https://github.com/msgpack/msgpack-c/blob/9b801f087ab7434f2ab1ab3c0f48a966c19d3b70/LICENSE_1_0.txt)。 |
| [spdlog](https://github.com/gabime/spdlog) | `3rdparty/spdlog` | `4a9ccf7e38e257feecce0c579a782741254eaeef` | MIT，Copyright (c) 2016 Gabi Melman。原许可文件同时列出 fmt 依赖。[LICENSE](https://github.com/gabime/spdlog/blob/4a9ccf7e38e257feecce0c579a782741254eaeef/LICENSE)。 |

## DeepEP 测试与量化代码

来源项目为 [deepseek-ai/DeepEP](https://github.com/deepseek-ai/DeepEP)。测试使用
`deep_ep_shca 1.1.1+das.opt1.dtk2604`，对应适配 fork 的 `ci-release` 分支
Commit `29cb937d91b278043b686b5f0c6dff848d5998c7`。已核对该对象的
`tests/utils.py` 和根许可文件。适配 fork 的公开来源链接待确认。

下列文件沿用了 DeepEP `tests/utils.py` 的分布式初始化、误差比较或反量化辅助代码。本分支调整了进程组配置，并将辅助代码接入 Graph50 和 ChunkedSync 测试。

- [DeepEP 对比测试辅助代码](hcu_test/compare/deepep/utils.py)
- [MORI 对比测试辅助代码](hcu_test/compare/mori/utils.py)
- [ChunkedSync 测试辅助代码](hcu_test/chunked_sync/utils.py)
- [ChunkedSync 正确性测试](hcu_test/chunked_sync/test_chunked_sync.py) 中的 `align_up` 和 `per_token_cast_back_generic`。反量化校验适配了 MORI 的量化类型参数和 BF16 分支。

[ChunkedSync 量化辅助头](src/ops/dispatch_combine/hcu_chunked_sync_quant.hpp) 参考 DeepEP 的 INT8/FP8 缩放和打包处理，为 HCU 重写了量化辅助函数及 staging 缓冲区写入。对应实现已在适配 fork 的 Commit `29cb937d91b278043b686b5f0c6dff848d5998c7` 中核对，位于 `csrc/kernels/utils.cuh` 和 `csrc/kernels/internode_ll.cu`。该头由 MORI 提交 `26e02784d82825f42f8fa26666559aa9f49f239d` 引入，保留现有 AMD 版权及 MIT 声明。

Copyright (c) 2025 DeepSeek，MIT。[DeepEP 许可原文](hcu_test/compare/deepep/LICENSE.DeepEP)。

## 随 ROCm/MORI 引入的源码

以下源码沿用或基于 [ROCm/MORI v0.1.0](https://github.com/ROCm/mori/tree/13ec475cf7503453bf2e236799b57e0b6c3429e8)。

| 组件 | 仓库内路径 | 来源、许可证和变更说明 |
| --- | --- | --- |
| Ionic 驱动定义 | [`ionic_dv.h`](include/mori/core/transport/rdma/providers/ionic/ionic_dv.h)、[`ionic_fw.h`](include/mori/core/transport/rdma/providers/ionic/ionic_fw.h) | 沿用上游文件及 AMD、Pensando 原声明。文件声明为 `GPL-2.0 OR Linux-OpenIB`，适用许可和分发范围待法务确认。 |
| MLX5 PRM 定义 | [`mlx5_prm.hpp`](include/mori/application/transport/rdma/providers/mlx5/mlx5_prm.hpp) | BSD-3-Clause。文件保留 6WIND S.A. 与 Mellanox Technologies, Ltd. 的版权。原始外部版本待核实。 |
| Shader SDMA | `include/mori/application/transport/sdma/`、[`anvil.cpp`](src/application/transport/sdma/anvil.cpp) | 上游源码注明原实现来自 [AARInternal/shader_sdma](https://github.com/AARInternal/shader_sdma) 的 David Sidler，原始外部 Commit 待核实。保留 MORI 文件的 AMD 版权、MIT 声明及原作者署名。本分支适配 DTK/HYHAL 队列创建和 HCU 拓扑错误文案。 |

### MORI InterNodeV1LL 派生实现

以下文件基于 ROCm/MORI `v0.1.0` 的 [InterNodeV1LL 实现](https://github.com/ROCm/mori/blob/13ec475cf7503453bf2e236799b57e0b6c3429e8/src/ops/dispatch_combine/internode_v1.cpp)，基线 Commit 为 `13ec475cf7503453bf2e236799b57e0b6c3429e8`。文件保留 Advanced Micro Devices, Inc. 的版权和 MIT 许可声明。HYGON 贡献见 [NOTICE](NOTICE)。

| 仓库内路径 | HYGON 改动 |
| --- | --- |
| [`src/ops/dispatch_combine/chunked_sync_internal.hpp`](src/ops/dispatch_combine/chunked_sync_internal.hpp) | 适配 ChunkedSync 内部参数、缓冲区和同步状态。 |
| [`src/ops/dispatch_combine/hcu_chunked_sync_bf16.cpp`](src/ops/dispatch_combine/hcu_chunked_sync_bf16.cpp) | 适配 HCU 的 BF16 Dispatch 和 Combine 路径。 |
| [`src/ops/dispatch_combine/hcu_chunked_sync_quant_multi.cpp`](src/ops/dispatch_combine/hcu_chunked_sync_quant_multi.cpp) | 优化多 Chunk 量化、流水线调度和同步。 |
| [`src/ops/dispatch_combine/hcu_chunked_sync_quant_single.cpp`](src/ops/dispatch_combine/hcu_chunked_sync_quant_single.cpp) | 优化单 Chunk 量化和 Dispatch 重叠路径。 |

## HYGON 原创拓扑选择源码的既有版权声明

提交 `ee5db0040cbcf5d5c9e953c54817e871a0f08d6f` 引入的 HCU GPU-NIC 自动拓扑选择、拓扑配置、探针和映射测试为 HYGON 原创。以下文件采用 MIT，并保留文件中既有的 AMD 版权声明。贡献范围见 [NOTICE](NOTICE)。

- `include/mori/application/topology/auto_select.hpp`
- `src/application/topology/auto_select.cpp`
- `src/application/topology/detail/config_file.hpp`
- `src/application/topology/detail/mapping.hpp`
- `src/application/topology/detail/nic_probe.hpp`
- `src/application/topology/detail/probe_types.hpp`
- `src/application/topology/nic_probe.cpp`
- `src/application/topology/nic_probe.hip`
- `tests/cpp/application/test_nic_mapping.cpp`

## HYGON 原创 SHCA RDMA 后端

HYGON 在提交 `56ce778a2f8600517fd0a31ed177a675fcbcb048` 中为 HCU 新增完整的 SHCA RDMA 后端。ROCm/MORI `v0.1.0` 基线未包含该后端。HYGON 的原创贡献包括 Host Provider、GPU 侧 RDMA 原语，以及共享 RDMA 和 MORI-SHMEM 代码中的 SHCA 接入。下列文件采用 MIT，保留已有的 AMD 版权和许可声明。SHCA SDK 头文件和库按其原许可使用。

- `include/mori/application/transport/rdma/providers/shca/shca.hpp`
- `src/application/transport/rdma/providers/shca/shca.cpp`
- `include/mori/core/transport/rdma/providers/shca/shca_device_primitives.hpp`
