# HCU 双机 16 卡性能测试复现指南

## 测试范围

本文档统一说明两类测试的复现步骤：

1. MORI `InterNodeV1LLChunkedSync` 默认路径独立测试；
2. DeepEP 分层低延迟路径与 MORI `InterNodeV1LLChunkedSync` 的 Graph50×3 端到端对比。

两类测试使用不同的计时和重复协议，数值不应直接交叉对比。

## 硬件与软件基线

| 项目 | 配置 |
|---|---|
| 测试日期 | 2026-12-10 |
| 节点 | 2 个计算节点 |
| HCU | 每节点 8 张 `gfx936`，共 16 rank |
| RDMA | 每节点 4 个天龙 SHCA 设备 |
| 拓扑 | 两节点使用一致的 `/root/topo.config` |
| EP | EP16 |
| Dispatch / Combine | INT8 per-token / BF16 |
| Python | CPython 3.10 |
| MORI | `0.1.dev251+g26e02784d`，commit `26e02784d82825f42f8fa26666559aa9f49f239d` |
| DeepEP | `deep_ep_shca 1.1.1+das.opt1.dtk2604` |

两个节点必须安装同一份 MORI wheel；运行对比测试时，还必须安装同一份
DeepEP SHCA wheel。MORI wheel 必须使用 `ENABLE_STANDARD_MOE_ADAPT=ON` 和
`USE_SHCA=ON` 构建。

## 测试接口

| 实现 | Dispatch | Combine | 关键配置 |
|---|---|---|---|
| DeepEP | `Buffer.low_latency_dispatch` | `Buffer.low_latency_combine` | `low_latency_mode=True`、`enable_combine_overlap=False`、`allow_mnnvl=False`、`quant_type=1`、`quant_group_size=0`、`async_finish=False`、`return_recv_hook=False` |
| MORI | `EpDispatchCombineOp.dispatch_standard_moe` | `EpDispatchCombineOp.combine_standard_moe` | `InterNodeV1LLChunkedSync`、`dispatch_quant_type=int8`、`chunk_size=32`、`combine_zero_copy=False` |

DeepEP 和 MORI 必须使用相同的 input、routing 和 weights。DeepEP 对比路径不启用
异步完成或 receive hook。

## 环境变量

两端的 `MASTER_ADDR` 都填节点 0 的可达地址，`MORI_TEST_SOCKET_IFNAME` 填本机到对端的路由所用网卡。请按[网络配置步骤](../hcu_test/benchmark/README.md)替换示例地址和网卡。

以下命令均从仓库根目录开始执行。启动器自动设置以下对比测试变量，无需提前导出。

```bash
# 两个实现共用
export HSA_USE_SVM=0
export HSA_FORCE_FINE_GRAIN_PCIE=1
export NCCL_SOCKET_IFNAME="$MORI_TEST_SOCKET_IFNAME"
export GLOO_SOCKET_IFNAME="$MORI_TEST_SOCKET_IFNAME"
export NCCL_IB_DISABLE=1
export OMP_NUM_THREADS=1

# DeepEP：分层低延迟路径 + SHCA GDA
export DEEPEP_ENABLE_LL_LAYERED_OPT=1
export DEEPEP_ENABLE_LL_LAYERED_DEVELOP=0
export DEEPEP_LL_LAYERED_OPT_TOKEN_NUMS_THRESHOLD=0
export DEEPEP_TEST_LL_ROUTE_TELEMETRY=0
export ROCSHMEM_GDR_DISABLE_XDP=1
export ROCSHMEM_BACKEND=gda
export ROCSHMEM_GDA_PROVIDER=shca
export ROCSHMEM_ALLOWED_IBV_DEVICES=shca_0,shca_1,shca_2,shca_3
export ROCSHMEM_TOPO_FILE_FORCE=/root/topo.config
export ROCSHMEM_GDA_RAIL_ONLY=1

# MORI：ChunkedSync 默认实现 + SHCA
export MORI_SHCA_DOORBELL_MODE=1
export MORI_CHUNKED_SYNC_IMPL=0
export MORI_CHUNKED_SYNC_COMBINE_MODE=l2_flush
export MORI_EP_LAUNCH_CONFIG_MODE=MANUAL
export MORI_RDMA_DEVICES=shca_0,shca_1,shca_2,shca_3
```

## 测试前检查

每轮测试前必须确认：

- 没有残留的 `test_chunked_sync.py`、`test_low_latency.py`、`spawn_main` 或训练进程；
- 两个节点的 16 张 HCU 均无显存占用，HCU 利用率为 0；
- 两个节点的 wheel、测试代码、`topo.config` 和运行参数完全一致；
- 本轮使用的控制端口和结果目录未被占用。

启动器不检查进程或 HCU 占用，请在启动前自行确认资源可用。

## 复现 MORI ChunkedSync 独立测试

测试入口位于 [`hcu_test/chunked_sync/`](../hcu_test/chunked_sync/README.md)。两端使用相同的模型、端口和测试参数，分别设置 `BASE_RANK`、本地网卡和日志目录。

### DeepSeek-V3 size

节点 0：

```bash
cd hcu_test/chunked_sync
MORI_TEST_LOG_DIR=./results/v3/round1/node0 \
BASE_RANK=0 MASTER_ADDR=192.0.2.10 MORI_TEST_SOCKET_IFNAME=eth0 MASTER_PORT=6768 \
  bash run_deepseek_v3.sh
```

节点 1：

```bash
cd hcu_test/chunked_sync
MORI_TEST_LOG_DIR=./results/v3/round1/node1 \
BASE_RANK=8 MASTER_ADDR=192.0.2.10 MORI_TEST_SOCKET_IFNAME=eth1 MASTER_PORT=6768 \
  bash run_deepseek_v3.sh
```

默认配置为 hidden=7168、top-k=8、experts=256、cur-token/rank=128 和
max-token/rank=128。正式数据要求独立启动 3 轮；每轮使用新的结果目录和未占用端口。

### DeepSeek-V4.1 size

如需测试 hidden=4096、top-k=6、experts=256，在两端进入 `hcu_test/chunked_sync` 后分别执行对应命令。

```bash
# 节点 0
BASE_RANK=0 MASTER_ADDR=192.0.2.10 MORI_TEST_SOCKET_IFNAME=eth0 MASTER_PORT=6868 bash run_deepseek_v4_1.sh
# 节点 1
BASE_RANK=8 MASTER_ADDR=192.0.2.10 MORI_TEST_SOCKET_IFNAME=eth1 MASTER_PORT=6868 bash run_deepseek_v4_1.sh
```

调整 token 数时，两端的 `NUM_TOKENS` 和 `MAX_NUM_TOKENS` 必须一致。以下以 V3 为例。

```bash
# 节点 0
NUM_TOKENS=32 MAX_NUM_TOKENS=128 BASE_RANK=0 MASTER_ADDR=192.0.2.10 MORI_TEST_SOCKET_IFNAME=eth0 MASTER_PORT=6968 bash run_deepseek_v3.sh
# 节点 1
NUM_TOKENS=32 MAX_NUM_TOKENS=128 BASE_RANK=8 MASTER_ADDR=192.0.2.10 MORI_TEST_SOCKET_IFNAME=eth1 MASTER_PORT=6968 bash run_deepseek_v3.sh
```

### 独立测试统计口径

- E2E：每个 rank 先预热 50 次，再进行 50 次 GPU event 测量并丢弃第一个样本；
- 以每个 rank 的平均时延作为 rank 结果，再取本轮 16 rank 最大值；
- Dispatch/Combine 来自另一轮逐 kernel profiler，分别汇总后再取 16 rank 最大值；
- 最终数据为 3 次独立进程启动所得集群最大值的 `mean ± sample std`；
- profiler 分阶段时延与 E2E event 时延来自不同测量过程，不能直接相加。

每个 rank 日志会输出 E2E、Dispatch、Combine 的时延与逻辑带宽。汇总时必须保留
每轮的最慢 rank 及其 rank 号，再对 3 轮集群最大值计算均值和样本标准差。

### 逻辑带宽字节口径

ChunkedSync 独立测试统一使用以下 algorithmic/logical bandwidth 口径：

```text
Dispatch bytes = tokens × top-k × (hidden + hidden / 128 × 4 + 16)
Combine bytes  = tokens × top-k × hidden × 2
E2E bytes      = Dispatch bytes + Combine bytes
Logical BW     = bytes / latency
```

Dispatch 按 1 byte 量化 payload、每 128 个 hidden 元素 4 bytes scale 和每次路由
16 bytes 元数据计算，Combine 按 BF16 payload 计算。该口径仅用于同类
MoE 通信结果比较，不代表实际 RDMA 传输字节数、协议开销或 NIC 物理带宽。

## 复现 DeepEP/MORI Graph50×3 对比

测试入口位于 [`hcu_test/compare/`](../hcu_test/compare/README.md)。将相同的 `compare/`
目录部署到两个节点的相同路径。

### 运行 DeepEP

节点 0：

```bash
cd hcu_test/compare
MASTER_ADDR=192.0.2.10 MORI_TEST_SOCKET_IFNAME=eth0 MASTER_PORT=29700 \
RESULT_DIR=./results/deepep_node0 \
  bash run_compare.sh deepep 0
```

节点 1：

```bash
cd hcu_test/compare
MASTER_ADDR=192.0.2.10 MORI_TEST_SOCKET_IFNAME=eth1 MASTER_PORT=29700 \
RESULT_DIR=./results/deepep_node1 \
  bash run_compare.sh deepep 1
```

### 运行 MORI

确认 DeepEP 两端均退出 0，并重新检查 16 张 HCU 空闲后运行 MORI。

节点 0：

```bash
cd hcu_test/compare
MASTER_ADDR=192.0.2.10 MORI_TEST_SOCKET_IFNAME=eth0 MASTER_PORT=29800 \
RESULT_DIR=./results/mori_node0 \
  bash run_compare.sh mori 0
```

节点 1：

```bash
cd hcu_test/compare
MASTER_ADDR=192.0.2.10 MORI_TEST_SOCKET_IFNAME=eth1 MASTER_PORT=29800 \
RESULT_DIR=./results/mori_node1 \
  bash run_compare.sh mori 1
```

默认配置为 hidden=7168、top-k=8、experts=256。测试 hidden=4096、top-k=6 时，
DeepEP 和 MORI 均追加相同参数，并使用新端口和结果目录：

```bash
--hidden 4096 --num-topk 6 --num-experts 256 \
--cur-tokens 1 16 32 64 128 --max-tokens 128
```

### 汇总对比结果

将节点 1 的两个结果目录复制到节点 0 的 `hcu_test/compare/results/` 后，在节点 0 汇总。

```bash
cd hcu_test/compare
python3 ./summarize_compare.py \
  --deepep ./results/deepep_node0 ./results/deepep_node1 \
  --mori   ./results/mori_node0   ./results/mori_node1 \
  --output ./results/comparison.csv
```

汇总脚本会检查：

- 16 rank 是否完整；
- 两个节点的进程是否都退出 0；
- INT8 per-token 配置和 correctness 标记；
- DeepEP/MORI 的 input、routing 和 weights SHA256 是否一致；
- Graph50×3 配置和统计口径是否一致。

任一节点非零退出、缺少 rank、正确性失败或输入哈希不一致时，不应使用该轮性能数据。

## 结果归档

每次发布结果应归档：

- 汇总报告与 CSV/JSON；
- 两节点原始 rank 日志；
- 运行环境快照、wheel 版本与 SHA256；
- 测试代码、启动命令和退出状态；
- 测试前后的 HCU 占用检查；
- 归档文件的 SHA256。

对外发布时应使用版本化 release artifact，不应在公开 README 中依赖本机绝对路径。
