# 第三方声明 / Third-Party Notices

本清单记录 `mori-0.1-develop` 的第三方子模块和引入源码。各组件的许可和版权以所列许可文件和源码声明为准。

## Git 子模块

下列固定提交沿用 ROCm/MORI `v0.1.0`。本分支未修改这些子模块的版本。

| 组件 | 仓库内路径 | 固定 Commit | 许可证和版权声明 |
| --- | --- | --- | --- |
| [msgpack-c](https://github.com/msgpack/msgpack-c) | `3rdparty/msgpack-c` | `9b801f087ab7434f2ab1ab3c0f48a966c19d3b70` | BSL-1.0。版权归属见 [COPYING](https://github.com/msgpack/msgpack-c/blob/9b801f087ab7434f2ab1ab3c0f48a966c19d3b70/COPYING)，随附的 Boost Predef 和 Boost Preprocessor 见 [NOTICE](https://github.com/msgpack/msgpack-c/blob/9b801f087ab7434f2ab1ab3c0f48a966c19d3b70/NOTICE)。[许可原文](https://github.com/msgpack/msgpack-c/blob/9b801f087ab7434f2ab1ab3c0f48a966c19d3b70/LICENSE_1_0.txt)。 |
| [spdlog](https://github.com/gabime/spdlog) | `3rdparty/spdlog` | `4a9ccf7e38e257feecce0c579a782741254eaeef` | MIT，Copyright (c) 2016 Gabi Melman。原许可文件同时列出 fmt 依赖。[LICENSE](https://github.com/gabime/spdlog/blob/4a9ccf7e38e257feecce0c579a782741254eaeef/LICENSE)。 |

## DeepEP 测试与量化代码

本项目的部分测试辅助代码和量化实现参考 [deepseek-ai/DeepEP](https://github.com/deepseek-ai/DeepEP)。性能对比使用 `deep_ep_shca 1.1.1+das.opt1.dtk2604`。

下列文件沿用了 DeepEP `tests/utils.py` 的分布式初始化、误差比较或反量化辅助代码。本分支调整了进程组配置，并将辅助代码接入 Graph50 和 ChunkedSync 测试。

- [DeepEP 对比测试辅助代码](hcu_test/compare/deepep/utils.py)
- [MORI 对比测试辅助代码](hcu_test/compare/mori/utils.py)
- [ChunkedSync 测试辅助代码](hcu_test/chunked_sync/utils.py)
- [ChunkedSync 正确性测试](hcu_test/chunked_sync/test_chunked_sync.py) 中的 `align_up` 和 `per_token_cast_back_generic`。反量化校验适配了 MORI 的量化类型参数和 BF16 分支。

[ChunkedSync 量化辅助头](src/ops/dispatch_combine/hcu_chunked_sync_quant.hpp) 参考 DeepEP 的 INT8/FP8 缩放和打包处理，HYGON 为 HCU 重写了量化辅助函数及 staging 缓冲区写入。参考文件为 `csrc/kernels/utils.cuh` 和 `csrc/kernels/internode_ll.cu`。该文件保留 AMD 版权和 MIT 许可声明。

Copyright (c) 2025 DeepSeek，MIT。[DeepEP 许可原文](hcu_test/compare/deepep/LICENSE.DeepEP)。

## 随 ROCm/MORI 引入的源码

以下源码沿用或基于 [ROCm/MORI v0.1.0](https://github.com/ROCm/mori/tree/13ec475cf7503453bf2e236799b57e0b6c3429e8)。

| 组件 | 仓库内路径 | 来源、许可证和变更说明 |
| --- | --- | --- |
| Ionic 驱动定义 | [`ionic_dv.h`](include/mori/core/transport/rdma/providers/ionic/ionic_dv.h)、[`ionic_fw.h`](include/mori/core/transport/rdma/providers/ionic/ionic_fw.h) | 沿用上游文件及 AMD、Pensando 原声明。文件声明为 `GPL-2.0 OR Linux-OpenIB`，适用许可和分发范围待法务确认。 |
| MLX5 PRM 定义 | [`mlx5_prm.hpp`](include/mori/application/transport/rdma/providers/mlx5/mlx5_prm.hpp) | 继承自 ROCm/MORI `v0.1.0`。本分支未修改该文件，保留 6WIND S.A. 和 Mellanox Technologies, Ltd. 的版权声明及 BSD-3-Clause 许可证标识。 |
| Shader SDMA | `include/mori/application/transport/sdma/`、[`anvil.cpp`](src/application/transport/sdma/anvil.cpp) | 继承自 ROCm/MORI `v0.1.0`。上游注明原实现来自 David Sidler 的 [AARInternal/shader_sdma](https://github.com/AARInternal/shader_sdma)。本分支保留上游各文件已有的版权、MIT 许可声明和原作者署名。三个头文件均未修改，仅在 `anvil.cpp` 中适配 DTK/HYHAL 队列创建和 HCU 拓扑错误提示。 |

## SHCA SDK

启用 SHCA 后端时，构建过程使用 SHCA SDK 提供的头文件和库。其使用和分发遵循 SDK 原有许可条款。HYGON 开发的 MORI 后端及集成工作见 [NOTICE](NOTICE)。
