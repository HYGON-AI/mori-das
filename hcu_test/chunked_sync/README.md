# InterNodeV1LLChunkedSync 双机性能测试

本目录用于测试 MORI 新增的
`EpDispatchCombineKernelType.InterNodeV1LLChunkedSync`。默认只运行该 kernel
的公开默认路径：

- `MORI_CHUNKED_SYNC_IMPL` 不设置，由库选择 `0`：单 Chunk、Dispatch 非 overlap；
- `MORI_CHUNKED_SYNC_COMBINE_MODE` 不设置，由库选择 `l2_flush`；
- INT8 per-token Dispatch（`GROUP_SIZE=0`）和 BF16 Combine；
- `chunk_size=32`、`block_num=32`、`rdma_block_num=16`、每 block 8 个 warp；
- 默认每 rank 测试 128 个 cur-token，capacity 为 128；可用 `NUM_TOKENS` 调整
  cur-token，每次启动只测试一个值。

每个 token case 先执行结构化输入和随机输入正确性检查，再执行性能测试；正确性检查
不计入性能结果。需要诊断或做实现对照时，可以显式切换实现、Combine 模式、量化和
launch 参数。

## 文件

| 文件 | 用途 |
|---|---|
| `test_chunked_sync.py` | 正确性与性能测试主体，kernel 固定为 `InterNodeV1LLChunkedSync` |
| `run_chunked_sync.sh` | 公共双机 EP16 执行器，一般不直接调用 |
| `run_deepseek_v3.sh` | DeepSeek-V3 size 入口 |
| `run_deepseek_v4_1.sh` | DeepSeek-V4.1 size 入口 |

旧的 `run_single_*` 和 `run_multi_*` 已移除，避免脚本名称与真正默认实现不一致。

## 两个默认 size

| 入口 | hidden | top-k | experts | token/rank | max token/rank |
|---|---:|---:|---:|---|---:|
| `run_deepseek_v3.sh` | 7168 | 8 | 256 | 128 | 128 |
| `run_deepseek_v4_1.sh` | 4096 | 6 | 256 | 128 | 128 |

`moe_intermediate_size` 不参与 MORI Dispatch/Combine op 配置，因此这里不设置。

## 前置条件

- 两节点各 8 张 HCU，默认总 world size 为 16；
- 两节点安装同一份启用了 `ENABLE_STANDARD_MOE_ADAPT=ON` 和 `USE_SHCA=ON`
  的 MORI wheel；
- 两节点均有可用的 `/root/topo.config`；
- 两端使用相同的 `MASTER_ADDR` 和 `MASTER_PORT`；
- 天龙设备默认使用 `shca_0,shca_1,shca_2,shca_3`。

两端的 `MASTER_ADDR` 都填节点 0 的可达地址，`MORI_TEST_SOCKET_IFNAME` 填本机到对端的路由所用网卡。请按[网络配置步骤](../benchmark/README.md)替换示例地址和网卡。

## 默认测试

在两个节点的仓库根目录分别执行 `cd hcu_test/chunked_sync`。两端使用相同的模型和测试参数，节点 0 设置 `BASE_RANK=0`，节点 1 设置 `BASE_RANK=8`。

DeepSeek-V3：

```bash
# 节点 0
BASE_RANK=0 MASTER_ADDR=192.0.2.10 MORI_TEST_SOCKET_IFNAME=eth0 MASTER_PORT=6768 \
  bash run_deepseek_v3.sh

# 节点 1
BASE_RANK=8 MASTER_ADDR=192.0.2.10 MORI_TEST_SOCKET_IFNAME=eth1 MASTER_PORT=6768 \
  bash run_deepseek_v3.sh
```

DeepSeek-V4.1：

```bash
# 节点 0
BASE_RANK=0 MASTER_ADDR=192.0.2.10 MORI_TEST_SOCKET_IFNAME=eth0 MASTER_PORT=6868 \
  bash run_deepseek_v4_1.sh

# 节点 1
BASE_RANK=8 MASTER_ADDR=192.0.2.10 MORI_TEST_SOCKET_IFNAME=eth1 MASTER_PORT=6868 \
  bash run_deepseek_v4_1.sh
```

每次启动只运行一个 cur-token。默认 `NUM_TOKENS=128`；调整 cur-token 时两个节点
必须设置相同的 `NUM_TOKENS`，并为新测试选择未占用的相同端口。

日志默认写入：

```text
logs/deepseek_v3/tokens_<N>/rank_<R>.log
logs/deepseek_v4_1/tokens_<N>/rank_<R>.log
```

启动终端会打印本节点首个 rank 的完整 D+C 和分阶段性能摘要。

## 切换实现选项

默认测试不要设置下面两个变量。只有对照和诊断时才显式设置，而且两个节点必须完全
一致。

### Dispatch 实现

| `MORI_CHUNKED_SYNC_IMPL` | 路径 |
|---:|---|
| 未设置或 `0` | 单 Chunk、Dispatch 非 overlap，默认 |
| `1` | 单 Chunk、Dispatch overlap |
| `2` | 多 Chunk回退实现 |

例如测试多 Chunk 回退：

```bash
MORI_CHUNKED_SYNC_IMPL=2 BASE_RANK=0 MASTER_ADDR=192.0.2.10 MORI_TEST_SOCKET_IFNAME=eth0 bash run_deepseek_v3.sh  # 节点 0
MORI_CHUNKED_SYNC_IMPL=2 BASE_RANK=8 MASTER_ADDR=192.0.2.10 MORI_TEST_SOCKET_IFNAME=eth1 bash run_deepseek_v3.sh  # 节点 1
```

### Combine 模式

| `MORI_CHUNKED_SYNC_COMBINE_MODE` | 行为 |
|---|---|
| 未设置或 `l2_flush` | cached buffer + 系统级 L2/HDP flush，默认 |
| `copy_to_uncached` | 将有效行复制到 uncached mirror |
| `uncached` | GEMM 直接写入 uncached Combine buffer |

例如：

```bash
MORI_CHUNKED_SYNC_COMBINE_MODE=uncached BASE_RANK=0 MASTER_ADDR=192.0.2.10 MORI_TEST_SOCKET_IFNAME=eth0 bash run_deepseek_v4_1.sh
MORI_CHUNKED_SYNC_COMBINE_MODE=uncached BASE_RANK=8 MASTER_ADDR=192.0.2.10 MORI_TEST_SOCKET_IFNAME=eth1 bash run_deepseek_v4_1.sh
```

不要把不同实现或 Combine 模式的日志写到同一目录。可用
`MORI_TEST_LOG_DIR=/path/to/new/results` 指定独立目录。

## 其他可覆盖参数

| 环境变量 | 默认值 | 说明 |
|---|---|---|
| `NUM_TOKENS` | `128` | 本次测试的 cur-token/rank，可调整 |
| `MAX_NUM_TOKENS` | `128` | handle capacity |
| `QUANT_TYPE` | `int8` | `bf16`、`int8` 或测试代码支持的 FP8 类型 |
| `GROUP_SIZE` | `0` | `0` 为 per-token，另支持 `128` |
| `MORI_TEST_BLOCK_NUM` | `32` | 总 block 数 |
| `MORI_TEST_RDMA_BLOCK_NUM` | `16` | RDMA block 数 |
| `MORI_TEST_WARP_NUM_PER_BLOCK` | `8` | 每 block warp 数 |
| `MORI_TEST_CHUNK_SIZE` | `32` | ChunkedSync 当前要求必须为 32 |
| `MORI_TEST_SKIP_PROFILE` | `0` | 设置为 1 跳过逐 kernel profile |
| `CORRECTNESS_ONLY` | `0` | 设置为 1 只执行正确性检查 |
| `MORI_BENCH_WARMUPS` | `50` | 性能预热次数 |
| `MORI_BENCH_TESTS` | `50` | 性能测量次数；第一个样本被丢弃 |

例如测试 32 cur-token，并跳过 profiler：

```bash
NUM_TOKENS=32 MORI_TEST_SKIP_PROFILE=1 \
  BASE_RANK=0 MASTER_ADDR=192.0.2.10 MORI_TEST_SOCKET_IFNAME=eth0 MASTER_PORT=6968 bash run_deepseek_v3.sh  # 节点 0
NUM_TOKENS=32 MORI_TEST_SKIP_PROFILE=1 \
  BASE_RANK=8 MASTER_ADDR=192.0.2.10 MORI_TEST_SOCKET_IFNAME=eth1 MASTER_PORT=6968 bash run_deepseek_v3.sh  # 节点 1
```

节点 1 必须使用完全相同的 `NUM_TOKENS`、`MAX_NUM_TOKENS` 和性能选项。

## 性能输出

每个 rank 日志包含：

- 完整 `Dispatch + Combine` 的平均、最小、最大延迟和逻辑带宽；
- 默认实现的 4 个 Dispatch kernel 和 3 个 Combine kernel；
- Dispatch/Combine 分阶段合计延迟和逻辑带宽。

`MORI_TEST_PROFILE_KERNELS` 可覆盖 profiler kernel 名称，
`MORI_TEST_PROFILE_DISPATCH_KERNELS` 可覆盖 Dispatch kernel 数量，
`MORI_PROFILE_DEBUG=1` 可打印完整 profiler 表。profiler 分阶段数据和完整 D+C event
计时是不同测量过程，不应直接相加代替端到端延迟。

逻辑带宽固定按以下口径计算：

```text
Dispatch bytes = tokens × top-k × (hidden + hidden / 128 × 4 + 16)
Combine bytes  = tokens × top-k × hidden × 2
E2E bytes      = Dispatch bytes + Combine bytes
Logical BW     = bytes / latency
```

这是为了比较同类 MoE 通信结果而统一的 algorithmic/logical bandwidth
口径，不代表实际 RDMA 传输字节数或 NIC 物理带宽。
