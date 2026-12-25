# MORI 1.2.5

本项目基于 [ROCm/MORI v1.2.5](https://github.com/ROCm/mori/tree/v1.2.5) 进行海光 HCU 平台适配，
面向 nmz（`gfx938`）和 bmz（`gfx936`）提供 DTK 构建与 Python Wheel 打包方式。

本分支重点适配 MORI-CCO 的对称内存访问、节点内 SDMA 数据搬运和基于 MLX5 的 RDMA 通信。
使用 HCU 超节点的开发者可以从 [CCO/LSA 验证指南](hcu_test/cco-lsa/HCU-CCO-LSA-TEST-GUIDE.md) 开始，
了解如何在 `gfx938` 上验证跨卡内存访问与同步。

## 主要特性

- **DTK 构建**。自动识别 DTK 工具链，探测 HIP FP4 类型和 DMA-BUF 接口，适配 CCO 与 SHMEM 的设备端 bitcode 构建。
- **CCO/LSA**。在 `gfx938` 上通过 DTK Fabric 句柄交换和映射对称内存窗口，使同一 LSA 通信组内的 HCU 可以直接访问对端内存。
- **CCO/SDMA**。适配 SDMA 队列创建、引擎选择、完成信号和二维拷贝，用于节点内经 HSL 搬运数据。
- **CCO/GDA**。适配 MLX5 RDMA 内存注册和设备端队列通知，使 HCU 可以直接发起 RDMA 操作。

## 与上游 MORI 的关系

Modified by Hygon Information Technology Co., Ltd.

本分支沿用 MORI 的模块化设计和 [MIT 许可证](LICENSE)。海光的适配工作主要集中在 DTK 工具链、
CCO 内存管理、SDMA 和 MLX5 通信路径。具体修改见 [海光贡献声明](NOTICE)。

| 项目 | 说明 |
|---|---|
| 上游项目 | [ROCm/MORI](https://github.com/ROCm/mori) |
| 基线版本 | [v1.2.5](https://github.com/ROCm/mori/tree/v1.2.5) |
| 基线提交 | [`41c5257d4b9f58a92a79866bb1068ee127f63bc4`](https://github.com/ROCm/mori/commit/41c5257d4b9f58a92a79866bb1068ee127f63bc4) |
| 适配方 | Hygon Information Technology Co., Ltd. |
| 第三方组件 | [来源与许可声明](THIRD_PARTY_NOTICES.md) |

## HCU 适配范围

| 平台 | 构建目标 | 当前验证范围 |
|---|---|---|
| nmz | `gfx938` | 提供 CCO/LSA、CCO/SDMA 和 CCO/RDMA 专项验证指南 |
| bmz | `gfx936` | 提供编译与打包方式。下方的 `gfx938` 专项验证指南不适用于该平台 |

部分通信功能仍在适配中。各组件的运行条件和验证范围以对应指南为准。

## 构建与安装

### 环境准备

以下命令在仓库根目录执行，假设 DTK 安装在 `/opt/dtk`，HIP 位于 `/opt/dtk/hip`。
请使用 Python 3.10 或更高版本，并在当前环境中安装与 DTK 匹配的 PyTorch 和 RDMA 开发库。
构建 MLX5 通信路径需要 libibverbs 和 libmlx5 的头文件及库文件。

```bash
git submodule update --init --recursive 3rdparty/spdlog 3rdparty/msgpack-c 3rdparty/redis-plus-plus
python -m pip install -r requirements-build.txt
```

根据目标平台选择下面一组命令。两组命令均使用 Release 配置，关闭 UMBP 并跳过打包阶段的算子预编译。

### nmz

```bash
ROCM_PATH=/opt/dtk \
HIP_PATH=/opt/dtk/hip \
MORI_GPU_ARCHS=gfx938 \
CMAKE_BUILD_TYPE=Release \
BUILD_UMBP=OFF \
MORI_SKIP_PRECOMPILE=1 \
python setup.py bdist_wheel
```

### bmz

```bash
ROCM_PATH=/opt/dtk \
HIP_PATH=/opt/dtk/hip \
MORI_GPU_ARCHS=gfx936 \
CMAKE_BUILD_TYPE=Release \
BUILD_UMBP=OFF \
MORI_SKIP_PRECOMPILE=1 \
python setup.py bdist_wheel
```

### 安装 Wheel

构建产物位于 `dist/` 目录。Python 发行包名为 `hcu_mori`，代码中使用 `import mori`。
当目录中只有本次构建的 Wheel 时，执行以下命令安装。

```bash
python -m pip install dist/hcu_mori-*.whl
```

为两个平台分别打包时，请在下一次构建前将生成的 Wheel 按平台归档。Wheel 文件名不包含
`gfx938` 或 `gfx936`，同一版本的两次构建可能生成同名文件。

## HCU 专项验证

以下指南面向 `gfx938`。C++ 测试使用独立的 CMake 构建目录，需要准备 MPI 开发环境。
每份指南都列出了所需设备、构建选项、运行命令和结果判定方法。

| 验证方向 | 检查内容 | 文档 |
|---|---|---|
| CCO/LSA | Fabric 句柄、对称内存映射、跨卡同步、AllReduce 和内存读写 | [LSA 验证指南](hcu_test/cco-lsa/HCU-CCO-LSA-TEST-GUIDE.md) |
| CCO/SDMA | 单机 2 卡和 8 卡的数据拷贝、二维拷贝、完成信号与队列同步 | [SDMA 验证指南](hcu_test/cco-sdma/HCU-CCO-SDMA-TEST-GUIDE.md) |
| CCO/RDMA | MLX5 单机通信、双机数据传输和跨节点网卡选择 | [RDMA 验证指南](hcu_test/cco-rdma/HCU-CCO-RDMA-TEST-GUIDE.md) |

## 许可证

本项目采用 [MIT 许可证](LICENSE)。使用、修改和分发时请保留原始版权与许可声明。
海光贡献见 [NOTICE](NOTICE)，第三方组件的版权与许可信息见 [第三方声明](THIRD_PARTY_NOTICES.md)。
