# DeepEP 与 MORI 天龙双机 16 卡 Graph50 性能对比

本指南记录原有的 Graph50×3 性能测试口径。GPU Event 和 Kineto 的运行方式见 [EP16 benchmark 指南](../benchmark/README.md)。

对比路径为 DeepEP 分层低延迟与 MORI
`InterNodeV1LLChunkedSync`，INT8 per-token，双机各 8 卡、全局 EP16。

## 统计口径

每个 token 配置按以下固定流程测试：

1. 将 50 组完整的 `Dispatch + Combine` 捕获到一张 CUDA Graph。
2. 正式 replay 该 Graph 3 次；每次 Graph 总耗时除以 50，得到一次 D+C 延迟。
3. 每次 replay 在 16 个 rank 间取最大值，形成 3 个“最慢 rank”样本。
4. 对这 3 个样本计算均值、样本标准差（`n-1`）和 CV，并由 rank 0 输出。

输入构造、正确性检查、Graph 捕获和 rank 间 barrier 均不计入时间。测试会在正式
replay 前将最终输出写成 NaN，随后检查 Graph 重放确实覆盖输出且结果正确。该模式计时使用 Graph replay。

默认配置：

| 项目 | 值 |
|---|---|
| tokens/rank | 1、16、32、64、128 |
| max tokens/rank | 128 |
| hidden / experts / top-k | 7168 / 256 / 8 |
| Dispatch / Combine | INT8 per-token / BF16 |
| Graph | 50 组 D+C |
| 正式 replay | 3 次 |
| 集群样本 | 每次 replay 的 16-rank 最大值 |

## 节点和软件

两端的 `MASTER_ADDR` 都填节点 0 的可达地址，`MORI_TEST_SOCKET_IFNAME` 填本机到对端的路由所用网卡。请按[网络配置步骤](../benchmark/README.md)替换示例地址和网卡。

| node-rank | 示例 IP | 示例网卡 | HCU 数量 |
|---:|---|---|---:|
| 0 | 192.0.2.10 | `eth0` | 8 |
| 1 | 192.0.2.11 | `eth1` | 8 |

两机默认使用 `/root/topo.config` 和 `shca_0,shca_1,shca_2,shca_3`。
不要再用 `torchrun` 或 `mpirun` 包裹测试入口；Python 脚本会在每台
机器内部 spawn 8 个进程。

两个容器应安装相同版本的 wheel。历史测试使用以下文件：

```text
deep_ep_shca-1.1.1+das.opt1.dtk2604-cp310-cp310-linux_x86_64.whl
mori-0.1.dev251+g26e02784d-cp310-cp310-linux_x86_64.whl
```

对比版本基线：

| 实现 | 包版本 | 来源 |
|---|---|---|
| DeepEP | `deep_ep_shca 1.1.1+das.opt1.dtk2604` | [第三方声明](../../THIRD_PARTY_NOTICES.md#deepep-测试与量化代码) |
| MORI | `0.1.dev251+g26e02784d` | `26e02784d82825f42f8fa26666559aa9f49f239d` |

MORI wheel 必须启用 `ENABLE_STANDARD_MOE_ADAPT=ON`；当前标准包 SHA256 为：

```text
0428fb4ba393316f4dc3a6f2e09cd6f13c6d8228dd1c6d18d002abfb29570725
```

## 对比接口

| 实现 | Dispatch | Combine | 关键配置 |
|---|---|---|---|
| DeepEP | `Buffer.low_latency_dispatch` | `Buffer.low_latency_combine` | `low_latency_mode=True`、`enable_combine_overlap=False`、`allow_mnnvl=False`、`quant_type=1`、`quant_group_size=0`、`async_finish=False`、`return_recv_hook=False` |
| MORI | `EpDispatchCombineOp.dispatch_standard_moe` | `EpDispatchCombineOp.combine_standard_moe` | `InterNodeV1LLChunkedSync`、`dispatch_quant_type=int8`、`chunk_size=32`、`combine_zero_copy=False` |

两个实现使用相同的 input、routing 和 weights。DeepEP 对比路径未启用异步完成
或 receive hook。

## 环境变量

`run_compare.sh` 自动配置环境。核心设置如下：

```bash
# 两个实现共用
export HSA_USE_SVM=0 HSA_FORCE_FINE_GRAIN_PCIE=1
export NCCL_SOCKET_IFNAME="$MORI_TEST_SOCKET_IFNAME" GLOO_SOCKET_IFNAME="$MORI_TEST_SOCKET_IFNAME"
export NCCL_IB_DISABLE=1
export OMP_NUM_THREADS=1

# DeepEP
export ROCSHMEM_GDR_DISABLE_XDP=1
export DEEPEP_ENABLE_LL_LAYERED_OPT=1
export DEEPEP_ENABLE_LL_LAYERED_DEVELOP=0
export DEEPEP_LL_LAYERED_OPT_TOKEN_NUMS_THRESHOLD=0
export DEEPEP_TEST_LL_ROUTE_TELEMETRY=0
export ROCSHMEM_BACKEND=gda ROCSHMEM_GDA_PROVIDER=shca
export ROCSHMEM_ALLOWED_IBV_DEVICES=shca_0,shca_1,shca_2,shca_3
export ROCSHMEM_TOPO_FILE_FORCE=/root/topo.config ROCSHMEM_GDA_RAIL_ONLY=1

# MORI
export MORI_SHCA_DOORBELL_MODE=1
export MORI_CHUNKED_SYNC_IMPL=0 MORI_CHUNKED_SYNC_COMBINE_MODE=l2_flush
export MORI_EP_LAUNCH_CONFIG_MODE=MANUAL
export MORI_RDMA_DEVICES=shca_0,shca_1,shca_2,shca_3
```

## 运行

在两端容器的仓库根目录执行 `cd hcu_test/compare`。先在各节点执行对应的 DeepEP 命令。

```bash
# 节点 0
MASTER_ADDR=192.0.2.10 MORI_TEST_SOCKET_IFNAME=eth0 bash run_compare.sh deepep 0
# 节点 1
MASTER_ADDR=192.0.2.10 MORI_TEST_SOCKET_IFNAME=eth1 bash run_compare.sh deepep 1
```

两端都成功退出后，再运行 MORI。

```bash
# 节点 0
MASTER_ADDR=192.0.2.10 MORI_TEST_SOCKET_IFNAME=eth0 bash run_compare.sh mori 0
# 节点 1
MASTER_ADDR=192.0.2.10 MORI_TEST_SOCKET_IFNAME=eth1 bash run_compare.sh mori 1
```

默认结果目录为 `./results/<后端>_node<节点编号>`。复测时使用 `RESULT_DIR` 指定新目录。

每个 token 完成后，node 0 终端直接输出类似：

```text
[MORI][tokens=32] slowest-rank samples(us)=[...] mean +/- std=... +/- ... us CV=...%
```

## 汇总对比

将节点 1 的两个结果目录复制到节点 0 的 `hcu_test/compare/results/`，在节点 0 的 `hcu_test/compare/` 下执行：

```bash
python3 ./summarize_compare.py \
  --deepep ./results/deepep_node0 \
            ./results/deepep_node1 \
  --mori   ./results/mori_node0 \
            ./results/mori_node1 \
  --output ./results/comparison.csv
```

汇总脚本检查 16 rank 完整性、正确性、固定 INT8 per-token 配置，以及两个后端的
输入、路由和权重哈希一致性，然后在终端打印 `mean +/- std` 和 MORI 加速比。

每个结果目录包含 `run.log`、`environment.txt`、`exit_code` 和每个 rank/token 的
JSON。任一节点非零退出、缺 rank 或哈希不匹配时，不应使用该轮数据。

## 已完成的双 size 测试

2026-12-10 已按上述 Graph50×3 口径完成 `7168/8/256` 和 `4096/6/256` 两组测试。
性能汇总见[仓库 README](../../README.md)。原始日志未随仓库提供。
