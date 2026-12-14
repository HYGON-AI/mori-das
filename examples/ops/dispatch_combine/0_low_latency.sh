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
export RANK=0
export WORLD_SIZE="$NUM_NODES"
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-eth0}"
export MORI_NUM_QP_PER_PE="${MORI_NUM_QP_PER_PE:-4}"
export MORI_RDMA_DEVICES=shca_0,shca_1,shca_2,shca_3
export MORI_APP_LOG_LEVEL="${MORI_APP_LOG_LEVEL:-INFO}"

if (( NUM_NODES < 2 )); then
  printf '%s\n' 'The InterNodeV1LL test requires at least two nodes' >&2
  exit 1
fi

export PYTHONUNBUFFERED=1
log_dir="${MORI_TEST_LOG_DIR:-./log/low_latency}"
mkdir -p -- "$log_dir"

{
  printf '[mori-test] node_rank=%s nodes=%s gpus_per_node=8 master=%s:%s kernel=InterNodeV1LL rdma_devices=%s\n' \
    "$RANK" "$NUM_NODES" "$MASTER_ADDR" "$MASTER_PORT" "$MORI_RDMA_DEVICES"
  python -u ./test_low_latency.py
} 2>&1 | tee "$log_dir/node_$RANK.log"
