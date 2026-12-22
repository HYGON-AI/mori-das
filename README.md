# mori-das

[English](#english) | [简体中文](#简体中文)

## English

`mori-das` builds on the open-source MORI project. [ROCm/MORI](https://github.com/ROCm/mori)

- Adapt functionality and optimize performance for Hygon HCU.
- Adapt MORI components such as MORI-EP, MORI-CCO, MORI-CCL, MORI-IO, and MORI-UMBP for the HCU hardware architecture, integrating public operators and extending platform-specific functionality.

### Upstream and license

The HCU adaptation branches use fixed upstream baselines. The public `main` branch uses the ROCm/MORI `main` branch baseline listed below, while the development branches use the fixed release tags.

| **Item** | **Reference** |
| --- | --- |
| Upstream project | MORI |
| Upstream repository | [ROCm/mori](https://github.com/ROCm/mori) |
| Upstream branch | `main` |
| Upstream baseline commit for `main` | `7725ab8061699ad428c395e8b7a73ac027470248` |
| Upstream baseline tags for development branches | [`v0.1.0`](https://github.com/ROCm/mori/tree/v0.1.0), [`v1.2.5`](https://github.com/ROCm/mori/tree/v1.2.5) |
| Development branch baseline commits | `mori-0.1-develop` → `13ec475cf7503453bf2e236799b57e0b6c3429e8`<br>`mori-1.2.5-develop` → `41c5257d4b9f58a92a79866bb1068ee127f63bc4` |
| License | [MIT License](LICENSE) |
| Third-party notices | [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) |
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
- Adapt MORI-CCO SDMA and IBGDA communication paths for HCU and provide correctness and performance validation.

#### Planned work for MORI 1.2.5

The adaptation priorities are listed below. Developers interested in contributing are welcome to contribute relevant code and participate in HCU adaptation and performance optimization.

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

MORI 1.2.5 provides CCO/LSA correctness tests.

### Acknowledgements and references

- Thanks to the MORI authors and contributors for the underlying communication library. [ROCm/MORI](https://github.com/ROCm/mori)

---

## 简体中文

`mori-das` 基于 [ROCm/MORI](https://github.com/ROCm/mori) 开源项目，开展如下工作：

- 面向 Hygon HCU 平台进行功能适配与性能优化。
- 结合 HCU 平台的硬件架构特性，围绕 MORI-EP、MORI-CCO、MORI-CCL、MORI-IO、MORI-UMBP 等 MORI 组件开展 HCU 平台适配，开发并集成公开算子与平台特定功能。

### 上游来源与许可证

HCU 适配分支以固定的上游基线为依据。公开 `main` 分支使用下表所列的 ROCm/MORI `main` 基线，开发分支使用固定发布 Tag。

| **项目**         | **信息**                                                     |
| ---------------- | ------------------------------------------------------------ |
| 上游项目         | MORI                                                         |
| 上游仓库         | [ROCm/mori](https://github.com/ROCm/mori)                    |
| 上游分支         | `main`                                                       |
| `main` 上游基线 Commit | `7725ab8061699ad428c395e8b7a73ac027470248`              |
| 开发分支上游基线 Tag | [`v0.1.0`](https://github.com/ROCm/mori/tree/v0.1.0)、[`v1.2.5`](https://github.com/ROCm/mori/tree/v1.2.5) |
| 开发分支上游基线 Commit | `mori-0.1-develop` → `13ec475cf7503453bf2e236799b57e0b6c3429e8`<br>`mori-1.2.5-develop` → `41c5257d4b9f58a92a79866bb1068ee127f63bc4` |
| 许可证           | [MIT License](LICENSE)                                       |
| 第三方声明       | [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)            |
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
- 适配 HCU 上 MORI-CCO 的 SDMA 和 IBGDA 通信路径，并提供正确性与性能验证。

#### MORI 1.2.5 后续工作

后续适配计划如下。欢迎感兴趣的开发者贡献相关代码，参与 HCU 适配与性能优化。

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

MORI 1.2.5 提供 CCO/LSA 正确性测试。

### 致谢与引用

- 感谢 MORI 的作者及贡献者提供通信库基础。 [ROCm/MORI](https://github.com/ROCm/mori)
