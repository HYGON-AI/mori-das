# Third-Party Notices / 第三方声明

This file records third-party components and source incorporated into the
`main-open` tree. Copyright and license terms are provided in the linked
notices and source files.

本文件记录 `main-open` 中的第三方组件和引入的第三方源码。版权声明和许可条款见所列许可文件与源码。

## Git submodules / Git 子模块

The revisions below are pinned by the Git tree and inherited from ROCm/MORI.
`main-open` carries no changes to these revisions.

| Component | Local path | Pinned revision | License and copyright notice |
| --- | --- | --- | --- |
| [msgpack-c](https://github.com/msgpack/msgpack-c) | `3rdparty/msgpack-c` | `9b801f087ab7434f2ab1ab3c0f48a966c19d3b70` | BSL-1.0. [COPYING](https://github.com/msgpack/msgpack-c/blob/9b801f087ab7434f2ab1ab3c0f48a966c19d3b70/COPYING) credits FURUHASHI Sadayuki. [NOTICE](https://github.com/msgpack/msgpack-c/blob/9b801f087ab7434f2ab1ab3c0f48a966c19d3b70/NOTICE) covers the bundled Boost Predef and Boost Preprocessor. [License text](https://github.com/msgpack/msgpack-c/blob/9b801f087ab7434f2ab1ab3c0f48a966c19d3b70/LICENSE_1_0.txt). |
| [redis-plus-plus](https://github.com/sewenew/redis-plus-plus) | `3rdparty/redis-plus-plus` | `a63ac43bf192772910b52e27cd2b42a6098a0071` | Apache-2.0. Source headers credit sewenew. [LICENSE](https://github.com/sewenew/redis-plus-plus/blob/a63ac43bf192772910b52e27cd2b42a6098a0071/LICENSE). |
| [SPDK](https://github.com/spdk/spdk) | `3rdparty/spdk` | `2ef883ef96e79c3cc16da02f667a7a58c2453f2f` | Primarily BSD-3-Clause, with BSD-2-Clause exceptions. Copyright notices are in the source files. [LICENSE](https://github.com/spdk/spdk/blob/2ef883ef96e79c3cc16da02f667a7a58c2453f2f/LICENSE). |
| [spdlog](https://github.com/gabime/spdlog) | `3rdparty/spdlog` | `4a9ccf7e38e257feecce0c579a782741254eaeef` | MIT. Copyright (c) 2016 Gabi Melman. The license file also identifies the fmt dependency. [LICENSE](https://github.com/gabime/spdlog/blob/4a9ccf7e38e257feecce0c579a782741254eaeef/LICENSE). |

### SPDK submodules / SPDK 嵌套子模块

Paths are relative to `3rdparty/spdk/`. The pinned SPDK tree supplies these revisions.

| Component and path | Pinned revision | License and copyright notice |
| --- | --- | --- |
| [dpdk](https://github.com/spdk/dpdk) | `e01bfcd05fe39f628392c8b29b880f5692de2224` | BSD-3-Clause for core libraries and drivers, with other licenses for specific files, including GPL-2.0 for kernel components. [Licenses and exceptions](https://github.com/spdk/dpdk/tree/e01bfcd05fe39f628392c8b29b880f5692de2224/license). |
| [intel-ipsec-mb](https://github.com/spdk/intel-ipsec-mb) | `935a3802883249ba3b12e566833994af7991e808` | BSD-3-Clause. Intel Corporation. [LICENSE](https://github.com/spdk/intel-ipsec-mb/blob/935a3802883249ba3b12e566833994af7991e808/LICENSE). |
| [isa-l](https://github.com/spdk/isa-l) | `6f420b14a1e3e091bc9d15f508a54f82c007483c` | BSD-3-Clause. Intel Corporation. [LICENSE](https://github.com/spdk/isa-l/blob/6f420b14a1e3e091bc9d15f508a54f82c007483c/LICENSE). |
| [isa-l-crypto](https://github.com/intel/isa-l_crypto) | `07d0b253843ace996aa5a44f538c9b83b085aba6` | BSD-3-Clause. Intel Corporation. [LICENSE](https://github.com/intel/isa-l_crypto/blob/07d0b253843ace996aa5a44f538c9b83b085aba6/LICENSE). |
| [libvfio-user](https://github.com/nutanix/libvfio-user) | `f922ada35b3ef47407687d19c63db1ea19c96550` | BSD-3-Clause. Nutanix. [LICENSE](https://github.com/nutanix/libvfio-user/blob/f922ada35b3ef47407687d19c63db1ea19c96550/LICENSE). |
| [ocf](https://github.com/Open-CAS/ocf) | `6ad1007e6fa47ff6468eaba0b304d77334c34d4a` | BSD-3-Clause. Intel Corporation. [LICENSE](https://github.com/Open-CAS/ocf/blob/6ad1007e6fa47ff6468eaba0b304d77334c34d4a/LICENSE). |
| [xnvme](https://github.com/xnvme/xnvme) | `be52a634c139647b14940ba8a3ff254d6b1ca8c4` | BSD-3-Clause. Simon A. F. Lund and Samsung Electronics Co., Ltd. [LICENSE](https://github.com/xnvme/xnvme/blob/be52a634c139647b14940ba8a3ff254d6b1ca8c4/LICENSE). |

## Source carried from ROCm/MORI / 随 ROCm/MORI 引入的源码

The following source is carried from ROCm/MORI at
[`7725ab8061699ad428c395e8b7a73ac027470248`](https://github.com/ROCm/mori/commit/7725ab8061699ad428c395e8b7a73ac027470248),
including MORI's existing changes and notices.

| Component | Local path | Source, license and modification notes |
| --- | --- | --- |
| SGLang KV Indexer protocol | [`sgl_kv_indexer.proto`](src/umbp/distributed/proto/sgl_kv_indexer.proto) | Copyright (c) 2026 The SGLang Authors, Apache-2.0. AMD retained the mutation subset, including its field numbers and RPC path, from [SGLang fork commit `818364e613564ad51ae7618f16cac3c77e6d1af8`](https://github.com/wuyl1/sglang/commit/818364e613564ad51ae7618f16cac3c77e6d1af8). [License](src/umbp/distributed/proto/LICENSE.sgl-kv-indexer) and [source notes](src/umbp/distributed/proto/README.sgl-kv-indexer.md). |
| [KIWI](https://github.com/AMDResearch/kiwi) queue and invoke code | `include/mori/cco/proxy/`, `src/cco/proxy/` | The [queue header](include/mori/cco/proxy/queue/queue.hpp) records KIWI revision `d7bb0d1`, AMD copyright and the MIT notice. MORI integrated the device-to-host queues and adapted names, architecture guards and queue behavior. |
| [AITER](https://github.com/ROCm/aiter) FlyDSL GEMM and scale code | [`_gemm_a8w8_8wave.py`](python/mori/ops/gemm_ar/_gemm_a8w8_8wave.py), [`_mxfp8_scale_lds.py`](python/mori/ops/gemm_ar/_mxfp8_scale_lds.py) | The file headers preserve Apache-2.0 notices for the FlyDSL Project Contributors and AMD modifications. MORI adapted the GEMM and scale-loading implementations. The exact external AITER revisions are not recorded in those headers. |
| AITER weight shuffle reference | [`_shuffle.py`](python/mori/ops/gemm_ar/_shuffle.py) | MORI documents this as a specialization of AITER's `shuffle_weight` for 2-D FP8 weights. The local file carries AMD's MIT notice. The exact source revision and attribution for the referenced implementation remain to be verified. |
| MLX5 PRM definitions | [`mlx5_prm.hpp`](include/mori/application/transport/rdma/providers/mlx5/mlx5_prm.hpp) | The header retains the BSD-3-Clause declaration and the 2016 notices for 6WIND S.A. and Mellanox Technologies, Ltd. The exact external source revision remains to be verified. |
| Ionic provider definitions | [`ionic_dv.h`](include/mori/application/transport/rdma/providers/ionic/ionic_dv.h), [`ionic_fw.h`](include/mori/core/transport/rdma/providers/ionic/ionic_fw.h) | The headers retain the AMD and Pensando copyright notices and the declaration `GPL-2.0 OR Linux-OpenIB`. The applicable licensing option and distribution scope still require review. |
