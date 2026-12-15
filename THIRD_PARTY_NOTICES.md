# 第三方声明 / Third-Party Notices

本文件记录 `mori-1.2.5-develop-op` 的第三方子模块、移植源码和沿用的上游声明。各组件的版权与许可条款见所列源码和许可原文。

## Git 子模块

以下 Git 子模块及其固定提交沿用 [ROCm/MORI v1.2.5](https://github.com/ROCm/mori/tree/41c5257d4b9f58a92a79866bb1068ee127f63bc4)。本分支保留这些固定提交。

| 组件 | 仓库内路径 | 固定 Commit | 许可证和版权声明 |
| --- | --- | --- | --- |
| [msgpack-c](https://github.com/msgpack/msgpack-c) | `3rdparty/msgpack-c` | `9b801f087ab7434f2ab1ab3c0f48a966c19d3b70` | BSL-1.0，版权归属见 [COPYING](https://github.com/msgpack/msgpack-c/blob/9b801f087ab7434f2ab1ab3c0f48a966c19d3b70/COPYING)。随附的 Boost Predef 和 Boost Preprocessor 见 [NOTICE](https://github.com/msgpack/msgpack-c/blob/9b801f087ab7434f2ab1ab3c0f48a966c19d3b70/NOTICE)。[许可原文](https://github.com/msgpack/msgpack-c/blob/9b801f087ab7434f2ab1ab3c0f48a966c19d3b70/LICENSE_1_0.txt)。 |
| [redis-plus-plus](https://github.com/sewenew/redis-plus-plus) | `3rdparty/redis-plus-plus` | `a63ac43bf192772910b52e27cd2b42a6098a0071` | Apache-2.0，源码保留 sewenew 版权声明。[LICENSE](https://github.com/sewenew/redis-plus-plus/blob/a63ac43bf192772910b52e27cd2b42a6098a0071/LICENSE)。 |
| [SPDK](https://github.com/spdk/spdk) | `3rdparty/spdk` | `2ef883ef96e79c3cc16da02f667a7a58c2453f2f` | 主要为 BSD-3-Clause，部分文件使用 BSD-2-Clause。版权和例外见源码与 [LICENSE](https://github.com/spdk/spdk/blob/2ef883ef96e79c3cc16da02f667a7a58c2453f2f/LICENSE)。 |
| [spdlog](https://github.com/gabime/spdlog) | `3rdparty/spdlog` | `4a9ccf7e38e257feecce0c579a782741254eaeef` | MIT，Copyright (c) 2016 Gabi Melman。许可文件也列出了 fmt 依赖。[LICENSE](https://github.com/gabime/spdlog/blob/4a9ccf7e38e257feecce0c579a782741254eaeef/LICENSE)。 |

### SPDK 的嵌套子模块

下列组件位于 `3rdparty/spdk/` 下，版本由上述 SPDK 提交固定。

| 组件和相对路径 | 固定 Commit | 许可证和版权声明 |
| --- | --- | --- |
| [dpdk](https://github.com/spdk/dpdk) | `e01bfcd05fe39f628392c8b29b880f5692de2224` | 核心库和驱动主要使用 BSD-3-Clause。内核组件和例外条款见上游 [许可目录](https://github.com/spdk/dpdk/tree/e01bfcd05fe39f628392c8b29b880f5692de2224/license)及逐文件声明。 |
| [intel-ipsec-mb](https://github.com/spdk/intel-ipsec-mb) | `935a3802883249ba3b12e566833994af7991e808` | BSD-3-Clause，Intel Corporation。[LICENSE](https://github.com/spdk/intel-ipsec-mb/blob/935a3802883249ba3b12e566833994af7991e808/LICENSE)。 |
| [isa-l](https://github.com/spdk/isa-l) | `6f420b14a1e3e091bc9d15f508a54f82c007483c` | BSD-3-Clause，Intel Corporation。[LICENSE](https://github.com/spdk/isa-l/blob/6f420b14a1e3e091bc9d15f508a54f82c007483c/LICENSE)。 |
| [isa-l-crypto](https://github.com/intel/isa-l_crypto) | `07d0b253843ace996aa5a44f538c9b83b085aba6` | BSD-3-Clause，Intel Corporation。[LICENSE](https://github.com/intel/isa-l_crypto/blob/07d0b253843ace996aa5a44f538c9b83b085aba6/LICENSE)。 |
| [libvfio-user](https://github.com/nutanix/libvfio-user) | `f922ada35b3ef47407687d19c63db1ea19c96550` | BSD-3-Clause，Nutanix。[LICENSE](https://github.com/nutanix/libvfio-user/blob/f922ada35b3ef47407687d19c63db1ea19c96550/LICENSE)。 |
| [ocf](https://github.com/Open-CAS/ocf) | `6ad1007e6fa47ff6468eaba0b304d77334c34d4a` | BSD-3-Clause，Intel Corporation。[LICENSE](https://github.com/Open-CAS/ocf/blob/6ad1007e6fa47ff6468eaba0b304d77334c34d4a/LICENSE)。 |
| [xnvme](https://github.com/xnvme/xnvme) | `be52a634c139647b14940ba8a3ff254d6b1ca8c4` | BSD-3-Clause，Simon A. F. Lund 和 Samsung Electronics Co., Ltd.。[LICENSE](https://github.com/xnvme/xnvme/blob/be52a634c139647b14940ba8a3ff254d6b1ca8c4/LICENSE)。 |

## 随 ROCm/MORI v1.2.5 引入的源码

直接来源为 [ROCm/MORI 固定基线 `41c5257d4b9f58a92a79866bb1068ee127f63bc4`](https://github.com/ROCm/mori/tree/41c5257d4b9f58a92a79866bb1068ee127f63bc4)。

| 组件 | 仓库内路径 | 许可证和来源说明 |
| --- | --- | --- |
| Ionic 驱动定义 | [`ionic_dv.h`](include/mori/application/transport/rdma/providers/ionic/ionic_dv.h)、[`ionic_fw.h`](include/mori/core/transport/rdma/providers/ionic/ionic_fw.h) | 两个文件均从上述 ROCm/MORI `v1.2.5` 固定基线原样继承，并已核对逐字节一致。保留各文件原有的 AMD、Pensando 版权声明及 `GPL-2.0 OR Linux-OpenIB` 许可证声明。适用许可及分发范围待法务确认。 |
| MLX5 PRM 定义 | [`mlx5_prm.hpp`](include/mori/application/transport/rdma/providers/mlx5/mlx5_prm.hpp) | BSD-3-Clause，保留 6WIND S.A. 和 Mellanox Technologies, Ltd. 版权声明。更早的外部版本待核实。 |
| Shader SDMA | `include/mori/application/transport/sdma/`、`include/mori/core/transport/sdma/`、[`anvil.cpp`](src/application/transport/sdma/anvil.cpp) | MORI 源码注明参考 David Sidler 的 [AARInternal/shader_sdma](https://github.com/AARInternal/shader_sdma)。保留原署名和现有 MIT 声明。更早的外部 Commit 待核实。 |
| SGLang KV Indexer 协议 | [`sgl_kv_indexer.proto`](src/umbp/distributed/proto/sgl_kv_indexer.proto) | Copyright (c) 2026 The SGLang Authors，Apache-2.0。AMD 从 SGLang fork 的 `818364e613564ad51ae7618f16cac3c77e6d1af8` 保留写入相关的协议子集。[许可原文](src/umbp/distributed/proto/LICENSE.sgl-kv-indexer)与[来源说明](src/umbp/distributed/proto/README.sgl-kv-indexer.md)。 |
| AITER FlyDSL GEMM 与权重重排 | [`_gemm_a8w8_8wave.py`](python/mori/ops/gemm_ar/_gemm_a8w8_8wave.py)、[`_mxfp8_scale_lds.py`](python/mori/ops/gemm_ar/_mxfp8_scale_lds.py)、[`_shuffle.py`](python/mori/ops/gemm_ar/_shuffle.py) | GEMM 与 scale-loading 文件保留 FlyDSL Project Contributors 和 AMD 的 Apache-2.0 声明；权重重排文件保留已有 MIT 声明并注明参考 AITER 的 `shuffle_weight`。实际 [AITER](https://github.com/ROCm/aiter) 版本及权重重排参考代码的归属待核实。 |

## MORI DTK 适配配置

[`include/mori/build_config.hpp`](include/mori/build_config.hpp) 由 MORI 提交 `7696ea2836d64cb91b500a1ba921ba6a4d0fb95f` 引入，定义 `MORI_USE_DTK`，供 DTK CCO 和 JIT v2 代码选择 DTK 路径。文件登记 HYGON 的构建适配贡献，同时保留已有 AMD 版权和 MIT 声明。
