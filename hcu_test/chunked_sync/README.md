# InterNodeV1LLChunkedSync 两节点性能测试

此目录固定测试 `InterNodeV1LLChunkedSync`，不读取 `MORI_TEST_KERNEL_TYPE`
切换路径。代码从 `../2nodes-int8-Internodev1llNative/` 复制并适配：

- `kernel_type` 固定为 `InterNodeV1LLChunkedSync`；
- `dispatch_quant_type=None` 走独立的 BF16 Dispatch/Combine 实现；
- `dispatch_quant_type=Int8/Fp8` 走 ChunkedSync 内部量化实现；
- 量化路径的 `chunk_size` 固定为 32；
- `warp_num_per_block=8`（Dispatch 要求 8/16，Combine 要求 4/8，取 8 同时满足）；
- 性能 profile 换成 ChunkedSync 的默认 7 个 kernel（见下表）；
- 其它量化、routing、正确性检查与 Native 测试一致。

仅当 `dispatch_quant_type=Int8/Fp8` 时，ChunkedSync 量化实现才由
`MORI_CHUNKED_SYNC_IMPL` 选择：

| 值 | 实现 |
|---|---|
| `0` | 单 Chunk + Dispatch 非 overlap（默认，未设置时也走该路径） |
| `1` | 单 Chunk + Dispatch overlap |
| `2` | 多 Chunk 回退实现 |

三者使用同一份测试逻辑和对应的 profile kernel 列表，
便于保持配置对等。

量化 Combine 只暴露一个模式变量
`MORI_CHUNKED_SYNC_COMBINE_MODE`：

| 值 | GEMM 目标 | Combine 前处理 |
|---|---|---|
| `l2_flush` | cached | 系统级 L2/HDP flush 后直接消费（默认） |
| `copy_to_uncached` | cached | 额外算子把有效行 copy 到 uncached mirror |
| `uncached` | uncached | GEMM 直接写 Combine 消费的 uncached buffer |

BF16 路径保留原始实现和原始资源初始化/释放流程，不读取
`MORI_CHUNKED_SYNC_IMPL` 或 `MORI_CHUNKED_SYNC_COMBINE_MODE`。

| 脚本 | hidden | topk | experts | capacity/rank | 对应 |
|---|---|---|---|---|---|
| `run_multi_native.sh` | 7168 | 8 | 256 | 128 | Native size，显式多 Chunk 回退路径 |
| `run_multi_v4_flash.sh` | 4096 | 6 | 256 | 128 | DeepSeek-V4-Flash size，显式多 Chunk 回退路径 |
| `run_single_native.sh` | 7168 | 8 | 256 | 128 | Native size，默认单 Chunk |
| `run_single_v4_flash.sh` | 4096 | 6 | 256 | 128 | DeepSeek-V4-Flash size，默认单 Chunk |

`moe_intermediate_size` 是 DeepGEMM 的维度，不参与 MoRI dispatch/combine
的 op 配置，因此只在日志里打印，不传给 op。

## 运行

两节点先安装同一份从当前库构建的 wheel（需包含 `InterNodeV1LLChunkedSync`）。
每个节点 8 张 HCU，在本目录启动，节点 0 地址需要对节点 1 可达：

```bash
# Native size
# 节点 0（10.41.103.8）
MASTER_ADDR=10.41.103.8 MASTER_PORT=6768 BASE_RANK=0 bash run_multi_native.sh
# 节点 1（10.41.103.6）
MASTER_ADDR=10.41.103.8 MASTER_PORT=6768 BASE_RANK=8 bash run_multi_native.sh
```

```bash
# 精度模型 size
MASTER_ADDR=10.41.103.8 MASTER_PORT=6768 BASE_RANK=0 bash run_multi_v4_flash.sh   # 节点 0
MASTER_ADDR=10.41.103.8 MASTER_PORT=6768 BASE_RANK=8 bash run_multi_v4_flash.sh   # 节点 1
```

```bash
# 精度模型 size，默认单 Chunk：两个节点使用相同命令，仅 BASE_RANK 不同。
MASTER_ADDR=10.41.103.8 MASTER_PORT=6768 BASE_RANK=0 bash run_single_v4_flash.sh   # 节点 0
MASTER_ADDR=10.41.103.8 MASTER_PORT=6768 BASE_RANK=8 bash run_single_v4_flash.sh   # 节点 1
```

默认 INT8、`GROUP_SIZE=0`（per-token scale，`scale_dim=1`）、
`MORI_CHUNKED_SYNC_COMBINE_MODE=l2_flush`、`block=32`、`RDMA block=16`、`warp/block=8`。
可用 `NUM_TOKENS`、`MAX_NUM_TOKENS`、`HIDDEN`、`NUM_TOPK`、`NUM_EXPERTS`、
`GROUP_SIZE` 等环境变量覆盖。日志默认写入
`log_chunkedsync_native_size_group_0/` 或
`log_chunkedsync_deepseek_v4_flash_size_group_0/`。

若不使用包装脚本，不设置 `MORI_CHUNKED_SYNC_IMPL` 即使用
单 Chunk + Dispatch 非 overlap。只在对照或诊断时显式设置为 `1`
或 `2`，并确保所有 PE 取值一致。

`CORRECTNESS_ONLY=1` 只跑固定输入和随机输入正确性检查，不做性能测试。

## 性能输出

e2e 输出为 Dispatch + Combine 的耗时与带宽。逐 kernel profile 默认包含：

| 阶段 | kernel |
|---|---|
| Dispatch | `EpDispatchCopyToStagingQuantFusedKernel` |
| Dispatch | `EpDispatchInterNodeFusedQuantChunkHcu` |
| Dispatch | `EpDispatchRdmaRecvHCU` |
| Dispatch | `DispatchSync_v0` |
| Combine | `Bf16PackedValidRowCopyKernel`（仅 `copy_to_uncached`） |
| Combine | `CombineSync_v0` |
| Combine | `EpCombineInterNodeFusedQuantChunkHcu` |
| Combine | `EpCombineAllFusedQuantChunkHcu` |

Dispatch 合计为前 4 项；Combine 默认为后 3 项，
`copy_to_uncached` 模式会在 `CombineSync_v0` 前增加 copy kernel。

- `MORI_TEST_SKIP_PROFILE=1` 跳过逐 kernel profiling；
- `MORI_PROFILE_DEBUG=1` 打印原始 profiler 表；
- `MORI_TEST_PROFILE_KERNELS` 用逗号分隔覆盖 kernel 名列表；
- `MORI_TEST_PROFILE_DISPATCH_KERNELS` 覆盖 Dispatch 的 kernel 数（默认 4）。

kernel 名按 profiler key 的子串匹配；找不到时打印 `NOT FOUND` 并跳过
Dispatch/Combine 合计，不会中断带宽测试。这样 kernel 改名不会把性能测试
变成硬失败。

## 正确性检查

沿用 Native 测试的 fixed/random 两种输入，验证量化输出、专家 token 数、
`packed_recv_src_info`（编码为 `rank * max_num_tokens + token_idx`）以及
Combine 结果；阈值 `calc_diff < 9e-4`（INT8）。

注意：ChunkedSync 的 `dispatch_standard_moe` 返回的 `packed_recv_layout_range`
是空 tensor，因此 Native 里基于 layout range 的检查会被跳过；token 计数、
source 信息和数据本身仍逐专家校验。

## 实测样例（2026-10-28）

环境：2 节点 × 8 rank（EP16），INT8，`GROUP_SIZE=0`，Combine 使用当时的 cached + copy 路径，
chunk_size=32，runtime 为移除 shmem size/超时判断后的 10-28 wheel
（SHA256 `1407b8fd…`），`MORI_TEST_SKIP_PROFILE=0`。以下均为 rank 0 输出，
rank 8 数值在同一量级。

| size | e2e avg | Dispatch 合计 | Combine 合计 |
|---|---|---|---|
| native（7168/8/256） | 449.8 µs，49.5 GB/s | 194.7 µs，39.0 GB/s | 265.8 µs，55.2 GB/s |
| DeepSeek-V4-Flash（4096/6/256） | 314.6 µs，30.4 GB/s | 150.8 µs，21.6 GB/s | 168.8 µs，37.3 GB/s |

native size 的逐 kernel（µs）：

```text
EpDispatchCopyToStagingQuantFusedKernel   7.75
EpDispatchInterNodeFusedQuantChunkHcu    79.46
EpDispatchRdmaRecvHCU                    82.82
DispatchSync_v0                          24.68
Bf16PackedValidRowCopyKernel             27.78
CombineSync_v0                            7.23
EpCombineInterNodeFusedQuantChunkHcu    217.10
EpCombineAllFusedQuantChunkHcu           13.73
```

两个 size 的正确性检查均通过（固定输入与随机输入的 Combine `diff` 分别为
3e-6 和 8e-6 量级）。
