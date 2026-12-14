#!/usr/bin/env bash
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

export MASTER_ADDR="${MASTER_ADDR:-10.211.9.33}"
export MASTER_PORT="${MASTER_PORT:-6768}"
export NUM_NODES="${NUM_NODES:-2}"
export MORI_SHCA_DOORBELL_MODE="${MORI_SHCA_DOORBELL_MODE:-1}"
export HSA_USE_SVM="${HSA_USE_SVM:-0}"

# The Python entry point reads WORLD_SIZE as a node count and spawns local ranks.
export RANK=1
export WORLD_SIZE="$NUM_NODES"
export GPU_PER_NODE="${GPU_PER_NODE:-8}"
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-eth0}"
export MORI_NUM_QP_PER_PE="${MORI_NUM_QP_PER_PE:-4}"
export MORI_RDMA_DEVICES=shca_0,shca_1,shca_2,shca_3
export MORI_APP_LOG_LEVEL="${MORI_APP_LOG_LEVEL:-INFO}"

log_dir="${MORI_TEST_LOG_DIR:-./log}"
mkdir -p -- "$log_dir"

{
  printf '[mori-test] node_rank=%s nodes=%s gpus_per_node=%s master=%s:%s kernel=v1_ll rdma_devices=%s\n' \
    "$RANK" "$NUM_NODES" "$GPU_PER_NODE" "$MASTER_ADDR" "$MASTER_PORT" "$MORI_RDMA_DEVICES"
  python -u ./test_dispatch_combine_internode.py \
    --cmd test \
    --kernel-type v1_ll \
    --dtype "${DTYPE:-bf16}" \
    --quant-type "${QUANT_TYPE:-none}" \
    --max-tokens "${MAX_NUM_TOKENS:-128}" \
    --num-qp "$MORI_NUM_QP_PER_PE"
} 2>&1 | tee "$log_dir/node_$RANK.log"
