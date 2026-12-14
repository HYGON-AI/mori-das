# mori-das

[English](#english) | [简体中文](#简体中文)

## English

`mori-das` builds on the open-source MORI project. [ROCm/MORI](https://github.com/ROCm/mori)

- Adapt functionality and optimize performance for Hygon HCU.
- Develop and integrate operators tuned to the HCU hardware architecture and extend platform-specific functionality.

### Upstream and license

The HCU adaptation branches use fixed upstream release tags. The current baselines are `v0.1.0` and `v1.2.5`.

| **Item** | **Reference** |
| --- | --- |
| Upstream project | MORI |
| Upstream repository | [ROCm/mori](https://github.com/ROCm/mori) |
| Upstream baseline tags | [`v0.1.0`](https://github.com/ROCm/mori/tree/v0.1.0), [`v1.2.5`](https://github.com/ROCm/mori/tree/v1.2.5) |
| Upstream baseline commits | `v0.1.0` → `13ec475cf7503453bf2e236799b57e0b6c3429e8`<br>`v1.2.5` → `41c5257d4b9f58a92a79866bb1068ee127f63bc4` |
| License | [MIT License](LICENSE) |
| Upstream README snapshot | [README_ORIGIN.md](README_ORIGIN.md), from ROCm's upstream `main` at `7725ab8061699ad428c395e8b7a73ac027470248` |

Third-party component sources, licenses, and copyright notices are listed in [Third-Party Notices](THIRD_PARTY_NOTICES.md).

### Hygon contributions

Modified by Hygon Information Technology Co., Ltd.

Copyright (c) 2026 Hygon Information Technology Co., Ltd.

Hygon's original contributions include the following.

#### MORI 0.1

- Adapt the DTK build for `gfx936` and `gfx938`.
- Adapt MORI-SHMEM's IBGDA path on `gfx936` and `gfx938` for the MLX5 and SHCA NIC backends.
- Enable MORI-SHMEM to select a NIC for each HCU using topology configuration or probe results.
- Adapt the MORI-EP `InterNodeV1LL` and `IntraNode` operators for `gfx936` and `gfx938`.
- Develop the HCU-specific `InterNodeV1LLChunkedSync` path, integrate the Standard MoE Dispatch and Combine APIs, and provide dual-host EP16 correctness tests and benchmarks.

#### Completed work in MORI 1.2.5

- Adapt the DTK build for `gfx936` and `gfx938`.
- Adapt CCO symmetric memory and Fabric LSA for `gfx938` supernodes and provide CCO/LSA correctness tests.
- Implement an HCU-optimized low-latency MoE communication path (EP-LL) for token dispatch, returning expert outputs, and weighted reduction using routing weights.
- Provide MORI-EP and DeepEP comparison benchmarks for EP8, EP16, and EP32.

MORI 1.2.5 EP-LL adapts low-latency Dispatch and Combine to HCU supernodes and adds HCU-specific optimizations. [DeepEP `v1.2.1` upstream reference](https://github.com/deepseek-ai/DeepEP/tree/v1.2.1)

The derived source retains DeepSeek's copyright and MIT license. On `mori-1.2.5-develop`, see `src/ops/dispatch_combine_v2/ORIGIN.DeepEP.md` for the source files, revision, and changes, and `LICENSE.DeepEP` in the same directory for the license text.

#### Planned work for MORI 1.2.5

The adaptation priorities are listed below. Developers interested in contributing are welcome to claim a module and work on HCU compatibility or performance optimizations.

- **EP-LL** Continue optimizing the Dispatch and Combine kernels.
- **MORI-CCO** Adapt the SDMA and IBGDA communication paths for HCU and add correctness and performance coverage.
- **EP v1 and EP v2** Adapt and optimize additional kernel types.
- **MORI-CCL** Adapt collective operations for HCU and validate single-host and cross-host configurations.
- **MORI-Fused** Adapt and benchmark fused operators for HCU.

Progress will be tracked on `mori-1.2.5-develop`. Include test results or reproduction steps with your patch.

MORI-IO HCU support is currently outside the adaptation plan. [Mooncake](https://github.com/HYGON-AI/mooncake-das) already provides similar functionality on HCU.

### Build and install

#### MORI 0.1 · MLX5 NIC backend

```bash
ROCM_PATH=/opt/dtk MORI_GPU_ARCHS=gfx936 USE_MLX5=ON USE_SHCA=OFF \
  ENABLE_STANDARD_MOE_ADAPT=ON MORI_PYBUILD_DIR=build-hcu-01-mlx5 \
  python setup.py bdist_wheel
```

#### MORI 0.1 · SHCA NIC backend

```bash
ROCM_PATH=/opt/dtk MORI_GPU_ARCHS=gfx936 USE_SHCA=ON USE_MLX5=OFF \
  ENABLE_STANDARD_MOE_ADAPT=ON MORI_PYBUILD_DIR=build-hcu-01-shca \
  python setup.py bdist_wheel
```

The MLX5 and SHCA builds can produce identically named wheels in `dist/`. Save the first wheel before building the other backend in the same checkout.

#### MORI 1.2.5 · gfx936 and gfx938

```bash
ROCM_PATH=/opt/dtk MORI_GPU_ARCHS='gfx936;gfx938' MORI_SKIP_PRECOMPILE=1 \
  python setup.py bdist_wheel
```

### Correctness tests and benchmarks

The benchmarks focus on `InterNodeV1LLChunkedSync` for MORI 0.1 and supernode EP-LL for MORI 1.2.5. MORI 1.2.5 also includes CCO/LSA correctness tests.

| Adaptation | Test scope |
| --- | --- |
| 0.1 | The `gfx936` SHCA validation baseline uses dual-host EP16 with eight HCU devices per host. It compares MORI-EP with DeepEP using INT8 per-token Dispatch and BF16 Combine. Timing options include GPU Event and Kineto, as well as Graph50×3. |
| 1.2.5 | CCO tests target Fabric LSA on `gfx938`, with build checks for `gfx936`. The EP-LL benchmark provides commands for single-host EP8 and EP16 and dual-host EP32. Both EP32 hosts must belong to the same Fabric domain. |

The 0.1 SHCA benchmark uses `deep_ep_shca` version `1.1.1+das.opt1.dtk2604` as its reference implementation, built from source commit `29cb937d91b278043b686b5f0c6dff848d5998c7`.

Both adaptation branches provide benchmark commands in `hcu_test/benchmark/README.md`. The 0.1 branch documents the operator design in `hcu_docs/INTER_NODE_V1_LL_CHUNKED_SYNC.md`. The 1.2.5 branch covers CCO validation and framework integration in `hcu_test/cco-lsa/README.md` and `hcu_docs/EP-LL-FRAMEWORK-INTEGRATION.md`, respectively.

### Acknowledgements and references

- Thanks to the MORI authors and contributors for the underlying communication library. [ROCm/MORI](https://github.com/ROCm/mori)
- Thanks to the DeepEP authors and contributors for the low-latency Dispatch and Combine implementation and the benchmark reference. [DeepEP](https://github.com/deepseek-ai/DeepEP)

---

## 简体中文

`mori-das` 基于 [ROCm/MORI](https://github.com/ROCm/mori) 开源项目，开展如下工作：

- 面向 Hygon HCU 平台进行功能适配与性能优化。
- 结合 HCU 平台的硬件架构特性，开发并集成针对性优化的算子，扩展平台特定功能。

### 上游来源与许可证

HCU 适配分支以固定的上游发布 Tag 为基线。当前适配版本为 `v0.1.0` 和 `v1.2.5`。

| **项目**         | **信息**                                                     |
| ---------------- | ------------------------------------------------------------ |
| 上游项目         | MORI                                                         |
| 上游仓库         | [ROCm/mori](https://github.com/ROCm/mori)                    |
| 上游基线 Tag     | [`v0.1.0`](https://github.com/ROCm/mori/tree/v0.1.0)、[`v1.2.5`](https://github.com/ROCm/mori/tree/v1.2.5) |
| 上游基线 Commit  | `v0.1.0` → `13ec475cf7503453bf2e236799b57e0b6c3429e8`<br>`v1.2.5` → `41c5257d4b9f58a92a79866bb1068ee127f63bc4` |
| 许可证           | [MIT License](LICENSE)                                       |
| 上游 README 备份 | [README_ORIGIN.md](README_ORIGIN.md)，来自 ROCm 上游 `main` 的 `7725ab8061699ad428c395e8b7a73ac027470248` 快照 |

第三方组件的来源、许可证和版权声明见 [第三方声明](THIRD_PARTY_NOTICES.md)。

### Hygon 贡献

Modified by Hygon Information Technology Co., Ltd.

Copyright (c) 2026 Hygon Information Technology Co., Ltd.

Hygon 原创贡献包括：

#### MORI 0.1

- 适配 `gfx936` 和 `gfx938` 的 DTK 构建。
- 适配 `gfx936` 和 `gfx938` 上的 MORI-SHMEM IBGDA 路径，支持 MLX5 和 SHCA 两种网卡后端。
- MORI-SHMEM 根据拓扑配置或探测结果，为每张 HCU 自动选择网卡。
- 适配 `gfx936` 和 `gfx938` 上的 MORI-EP `InterNodeV1LL` 和 `IntraNode` 算子。
- 开发 HCU 专属的 `InterNodeV1LLChunkedSync` 路径，集成 Standard MoE Dispatch、Combine 接口，并提供双机 EP16 正确性测试和性能基准。

#### MORI 1.2.5 已完成工作

- 适配 `gfx936` 和 `gfx938` 的 DTK 构建。
- 适配 `gfx938` 超节点上的 CCO 对称内存与 Fabric LSA 路径，并提供 CCO/LSA 正确性测试。
- 实现面向 HCU 优化的 MoE 低延迟通信通路（EP-LL），覆盖 token 分发、专家结果回传和路由权重加权归约。
- 提供 EP8、EP16、EP32 的 MORI-EP 与 DeepEP 对比基准。

MORI 1.2.5 的 EP-LL 以 [DeepEP `v1.2.1`](https://github.com/deepseek-ai/DeepEP/tree/v1.2.1) 为上游参考，适配 HCU 超节点上的低延迟 Dispatch 和 Combine，并加入 HCU 专用优化。

派生源码保留 DeepSeek 的版权声明和 MIT 许可证。实际迁移使用的源码文件、版本和改动见 `mori-1.2.5-develop` 分支的 `src/ops/dispatch_combine_v2/ORIGIN.DeepEP.md`，许可全文见同目录的 `LICENSE.DeepEP`。

#### MORI 1.2.5 后续工作

后续适配计划如下。欢迎感兴趣的开发者认领对应模块，参与 HCU 适配与性能优化。

- **EP-LL** 继续优化 Dispatch 和 Combine 内核性能。
- **MORI-CCO** 适配 HCU 上的 SDMA 和 IBGDA 通信路径，并补充正确性与性能验证。
- **EP v1 和 EP v2** 适配和优化各类内核。
- **MORI-CCL** 适配 HCU 集合通信算子，逐步验证单机和跨节点场景。
- **MORI-Fused** 开展面向 HCU 的融合算子适配与性能验证。

后续进展将在 `mori-1.2.5-develop` 分支持续更新。提交补丁时，请附上测试结果或复现步骤。

MORI-IO 暂无 HCU 适配计划。HCU 平台已可通过 [Mooncake](https://github.com/HYGON-AI/mooncake-das) 使用同类功能。

### 构建与安装

#### MORI 0.1 · MLX5 网卡后端

```bash
ROCM_PATH=/opt/dtk MORI_GPU_ARCHS=gfx936 USE_MLX5=ON USE_SHCA=OFF \
  ENABLE_STANDARD_MOE_ADAPT=ON MORI_PYBUILD_DIR=build-hcu-01-mlx5 \
  python setup.py bdist_wheel
```

#### MORI 0.1 · SHCA 网卡后端

```bash
ROCM_PATH=/opt/dtk MORI_GPU_ARCHS=gfx936 USE_SHCA=ON USE_MLX5=OFF \
  ENABLE_STANDARD_MOE_ADAPT=ON MORI_PYBUILD_DIR=build-hcu-01-shca \
  python setup.py bdist_wheel
```

MLX5 和 SHCA 构建可能在 `dist/` 生成同名 wheel。在同一份源码中切换后端前，请先保存已生成的 wheel。

#### MORI 1.2.5 · gfx936 和 gfx938

```bash
ROCM_PATH=/opt/dtk MORI_GPU_ARCHS='gfx936;gfx938' MORI_SKIP_PRECOMPILE=1 \
  python setup.py bdist_wheel
```

### 正确性测试与性能基准

性能基准聚焦于 MORI 0.1 的 `InterNodeV1LLChunkedSync` 路径和 MORI 1.2.5 的超节点 EP-LL 路径。1.2.5 另外提供 CCO/LSA 正确性测试。

| 适配版本 | 测试范围 |
| --- | --- |
| 0.1 | `gfx936` + SHCA 的验证基线为双机 EP16，每台 8 张 HCU。对比 MORI-EP 和 DeepEP 的 INT8 per-token Dispatch 与 BF16 Combine。支持 GPU Event、Kineto 以及原有的 Graph50×3 计时。 |
| 1.2.5 | CCO 测试面向 `gfx938` 的 Fabric LSA，`gfx936` 对该路径做编译验证。EP-LL 基准提供单机 EP8、EP16 和双机 EP32 的启动命令。EP32 两台主机须位于同一个 Fabric 域。 |

0.1 的 SHCA 性能对比使用 `deep_ep_shca` `1.1.1+das.opt1.dtk2604` 作为参考实现，对应源码提交为 `29cb937d91b278043b686b5f0c6dff848d5998c7`。

两个适配分支均在 `hcu_test/benchmark/README.md` 提供测试命令。0.1 算子设计见该分支的 `hcu_docs/INTER_NODE_V1_LL_CHUNKED_SYNC.md`；1.2.5 的 CCO 验证和框架接入分别见该分支的 `hcu_test/cco-lsa/README.md` 和 `hcu_docs/EP-LL-FRAMEWORK-INTEGRATION.md`。

### 致谢与引用

- 感谢 MORI 的作者及贡献者提供通信库基础。 [ROCm/MORI](https://github.com/ROCm/mori)
- 感谢 DeepEP 的作者及贡献者提供低延迟 Dispatch、Combine 实现和性能对比参考。 [DeepEP](https://github.com/deepseek-ai/DeepEP)
