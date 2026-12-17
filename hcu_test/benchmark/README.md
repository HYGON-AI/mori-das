# MORI 0.1 HCU EP16 性能对比

本入口用于天龙 SHCA 双机性能测试。node0 和 node1 各使用 8 张卡，全局 EP16。DeepEP 走分层低延迟路径，MORI 走 `InterNodeV1LLChunkedSync`。两边都使用 INT8 per-token Dispatch 和 BF16 Combine。默认按 1.2.5 的方式输出 GPU Event 和 Kineto 两组结果，同时支持 0.1 原有的 Graph50×3 计时。

## 1. 确认主 IP 和网卡

在两个测试容器里查看 IPv4 地址和路由。

```bash
ip -br -4 addr show up
ip -4 route show
```

选定 node0 后，查询各自到对端测试 IP 的路由。下文的 `192.0.2.10`、`192.0.2.11` 和 `eth0`、`eth1` 仅为示例，执行前请替换为实际地址和网卡。

```bash
# node0
ip -4 route get 192.0.2.11
# node1
ip -4 route get 192.0.2.10
```

两端的 `--master-addr` 都填 node1 可访问的 **node0 IP**，`--socket-iface` 各取本机路由输出的 `dev`。用 `ss -ltn` 查看 node0 的端口占用，同一个后端的两端使用同一端口。TCP 控制面网卡通过 `--socket-iface` 传入，数据面 SHCA 设备通过 `--rdma-devices` 传入，默认 `shca_0,shca_1,shca_2,shca_3`。

DeepEP 读取 `/root/topo.config`，可以为各节点用 `--deepep-topo-file` 指定本地路径。MORI 按其自身的拓扑发现规则读取 `/root/topo.config`。应在每个节点核对设备和拓扑配置。

## 2. 核对参数并检查 HCU 空闲

在两端使用相同版本的测试代码、DTK、PyTorch 和对应 wheel。DeepEP 需要含 SHCA 和 LL 分层支持的包，MORI 需要启用 `ENABLE_STANDARD_MOE_ADAPT` 和 `USE_SHCA` 的 0.1 wheel。安装和测试基线见 [复现指南](../../hcu_docs/HCU_BENCHMARK_REPRODUCTION.md)。

| 模型 | 启动选项 | Hidden | Top-k | Experts |
| --- | --- | ---: | ---: | ---: |
| DeepSeek V3 | `--model v3`（默认） | 7168 | 8 | 256 |
| DeepSeek V4.1 Flash | `--model v4` | 4096 | 6 | 256 |

默认每 rank 处理 128 token，容量也是 128。两端、两个后端使用相同的模型、token 列表、容量和 seed。自定义形状可在 `--` 后传 `--hidden`、`--num-topk`、`--num-experts`。测试时专家总数须能整除 16。

在两台宿主机分别检查设备使用率和 KFD 进程。

```bash
/opt/hyhal/bin/hy-smi
/opt/hyhal/bin/hy-smi --showpids
```

确认两侧选定的卡都空闲再启动。需要指定不同的设备时，用 `--devices` 传入当前节点的 8 个可见设备索引。同一节点上的两个后端用相同的列表和顺序。

## 3. 双机运行

在两个容器的 `hcu_test/benchmark` 目录执行对应命令。每个代码块是一条启动命令。脚本负责设置环境并启动本机的 8 个 worker。先双机同时启动 DeepEP。两端都正常退出且设备已释放后，再双机同时启动 MORI。

**DeepEP · node0**

```bash
./run_lowl.sh deepep 0 --master-addr 192.0.2.10 --master-port 29700 --socket-iface eth0
```

**DeepEP · node1**

```bash
./run_lowl.sh deepep 1 --master-addr 192.0.2.10 --master-port 29700 --socket-iface eth1
```

**MORI · node0**

```bash
./run_lowl.sh mori 0 --master-addr 192.0.2.10 --master-port 29800 --socket-iface eth0
```

**MORI · node1**

```bash
./run_lowl.sh mori 1 --master-addr 192.0.2.10 --master-port 29800 --socket-iface eth1
```

加上 `--model v4` 可切换模型。在每条命令最后添加 `-- --cur-tokens 1 16 32 64 128 --max-tokens 128` 可在一次初始化后扫描多个 token 数。例如 MORI node0 的 V4.1 Flash 扫描命令：

```bash
./run_lowl.sh mori 0 --master-addr 192.0.2.10 --socket-iface eth0 --model v4 --result-dir results/v4_sweep/mori_node0 -- --cur-tokens 1 16 32 64 128 --max-tokens 128
```

使用原有 Graph50×3 口径时，在两个后端的四条启动命令中都加上 `--timing graph50`。

复测或切换 token 列表时，为四个节点/后端组合各指定新的 `--result-dir`。运行 `./run_lowl.sh --help` 可查看启动参数。

## 4. 收集结果并生成对比

每个测试目录包含 `run.log`、`environment.txt`、`exit_code`，以及每个 rank/token 的 JSON。把两个后端各自的两份结果集中到同一个容器。

### GPU Event 和 Kineto

GPU Event 对整对 Dispatch + Combine 计时。预热 50 次，再测 50 次并丢弃首个样本，输出每 rank 的平均、最短、最长延迟。Kineto 独立采样 30 对，DeepEP 按分层主 kernel 分阶段统计，MORI 按 ChunkedSync 的 Dispatch 和 Combine 各自的 kernel 平均耗时求和。MORI 的分阶段数值是 kernel 耗时之和，整对延迟以 Event 为准。

逻辑带宽按每条路由的 Dispatch INT8 payload、4 字节 scale、16 字节逻辑元数据和 Combine BF16 payload 计算。这个数值用于两后端对比，链路物理带宽可通过网卡计数器另行测量。

在 `hcu_test/benchmark` 下汇总 V3 固定 128 token 的结果：

```bash
python3 ../compare/summarize_compare.py --timing event-profile --tokens 128 \
  --deepep results/deepep_v3_ep16_event-profile_node0 results/deepep_v3_ep16_event-profile_node1 \
  --mori results/mori_v3_ep16_event-profile_node0 results/mori_v3_ep16_event-profile_node1 \
  --output results/v3_ep16_event_profile.csv
```

CSV 每行对应一个 token 点和一个 rank，包含两个后端的 Event 和分阶段 Kineto 延迟、带宽。JSON 中也保留了逐 kernel 的平均耗时。

### Graph50×3

保留 [0.1 原有的 Graph50×3 协议](../compare/README.md)。每个 token 点捕获 50 组完整的 Dispatch + Combine，再测量 3 次 replay。每次的延迟为 Graph 耗时除以 50，在 16 个 rank 中取最大值用于汇总。每个 rank 的本地样本也保存在 JSON 中。

```bash
python3 ../compare/summarize_compare.py --timing graph50 --tokens 128 \
  --deepep results/deepep_v3_ep16_graph50_node0 results/deepep_v3_ep16_graph50_node1 \
  --mori results/mori_v3_ep16_graph50_node0 results/mori_v3_ep16_graph50_node1 \
  --output results/v3_ep16_graph50.csv
```

两种汇总均核对节点退出状态、16 rank 覆盖、正确性及两边的输入、路由和权重哈希。扫描多个 token 时，汇总也传入完整的 `--tokens` 列表和实际结果目录。
