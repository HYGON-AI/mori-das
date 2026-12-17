# MORI InterNodeV1LLChunkedSync 双机 16 卡对比入口

本入口已替换原 `DeepEpLlOp` 测试，固定使用全局安装 wheel 的 `EpDispatchCombineKernelType.InterNodeV1LLChunkedSync`。

完整的安装、天龙环境变量、双机启动及 DeepEP 对比汇总步骤见 [天龙双机 16 卡性能对比 README](../README.md)。

在两个节点的仓库根目录分别执行 `cd hcu_test/compare`，替换示例 IP 和本机网卡后，各自执行对应节点的命令。

```bash
# 节点 0
MASTER_ADDR=192.0.2.10 MORI_TEST_SOCKET_IFNAME=eth0 bash run_compare.sh mori 0
# 节点 1
MASTER_ADDR=192.0.2.10 MORI_TEST_SOCKET_IFNAME=eth1 bash run_compare.sh mori 1
```

脚本强制设置 `MORI_SHCA_DOORBELL_MODE=1`、`HSA_USE_SVM=0`，使用现有 `/root/topo.config`。默认 INT8 per-token，hidden 7168、top-k 8、256 专家，扫描 1/16/32/64/128 token。每个 token 将 50 组 D+C 捕获到一张 Graph，正式 replay 3 次；每机内部 spawn 8 个进程，合计 EP16。
