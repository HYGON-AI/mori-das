# HCU 双机 16 卡测试

本目录收纳 MORI 在天龙网卡环境下的双机 16 卡测试。两套测试用途和计时协议不同，
结果不能混用。

双机性能对比的单命令启动方式见 [EP16 benchmark 指南](benchmark/README.md)。

| 目录 | 用途 | 主要统计口径 |
|---|---|---|
| [`compare/`](compare/README.md) | DeepEP 与 MORI 端到端性能对比 | GPU Event 和 Kineto，或 Graph50×3 慢 rank 统计 |
| [`chunked_sync/`](chunked_sync/README.md) | MORI `InterNodeV1LLChunkedSync` 正确性、调优和分阶段分析 | eager GPU event 测量完整 D+C，profiler 单独统计 Dispatch/Combine kernel |

## 如何选择

- 比较 DeepEP 与 MORI 的完整低延迟路径，使用 `compare/`；
- 查看 MORI 的 Dispatch、Combine、逐 kernel 时延或切换实现选项，使用
  `chunked_sync/`；
- 对外报告端到端加速比时使用 `compare/` 的 Graph50×3 数据；
- 对外报告 MORI 分阶段时延时使用 `chunked_sync/`，并注明 profiler 与端到端
  event 计时是不同测量过程。

两个目录均默认面向 2 节点 × 8 HCU、全局 EP16，并要求运行前确认 HCU 空闲。
两类测试的统一安装、环境变量、双节点命令、汇总检查和结果归档步骤见
[`HCU_BENCHMARK_REPRODUCTION.md`](../hcu_docs/HCU_BENCHMARK_REPRODUCTION.md)；脚本参数和专项说明见各自
README。

测试产生的 `results/`、`logs/` 和 Python 缓存不应提交到仓库；正式结果应单独归档，
并保留配置、原始 rank 日志、汇总文件和校验值。
