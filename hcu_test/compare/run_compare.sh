#!/usr/bin/env bash
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

# Run this comparison entry once on each host: node rank 0 on .32, rank 1 on .33.
set -euo pipefail
backend=${1:?Usage: bash run_compare.sh <deepep|mori> <node-rank> [test arguments]}
node_rank=${2:?Missing node rank}
shift 2
[[ "$backend" == deepep || "$backend" == mori ]] || { echo 'backend must be deepep or mori' >&2; exit 2; }
[[ "$node_rank" == 0 || "$node_rank" == 1 ]] || { echo 'node-rank must be 0 or 1' >&2; exit 2; }
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

export MASTER_ADDR=${MASTER_ADDR:-10.211.9.32}
export WORLD_SIZE=2 RANK=$node_rank
export HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
export HSA_USE_SVM=0 HSA_FORCE_FINE_GRAIN_PCIE=1
export NCCL_SOCKET_IFNAME=${NCCL_SOCKET_IFNAME:-eth0}
export GLOO_SOCKET_IFNAME=${GLOO_SOCKET_IFNAME:-eth0}
export NCCL_IB_DISABLE=1 OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
export TORCH_CPP_LOG_LEVEL=ERROR NCCL_DEBUG=WARN RCCL_DEBUG=WARN
unset PYTHONPATH ROCSHMEM_IPC_MNVL ROCSHMEM_IPC_MNVL_NPES DEEP_EP_NORMAL_MNVL

if [[ "$backend" == deepep ]]; then
    export MASTER_PORT=${MASTER_PORT:-29700}
    export DEEPEP_ENABLE_LL_LAYERED_OPT=1 DEEPEP_ENABLE_LL_LAYERED_DEVELOP=0
    export DEEPEP_LL_LAYERED_OPT_TOKEN_NUMS_THRESHOLD=0
    export DEEPEP_TEST_LL_ROUTE_TELEMETRY=0 ROCSHMEM_GDR_DISABLE_XDP=1
    export ROCSHMEM_BACKEND=gda ROCSHMEM_GDA_PROVIDER=shca
    export ROCSHMEM_ALLOWED_IBV_DEVICES=${ROCSHMEM_ALLOWED_IBV_DEVICES:-shca_0,shca_1,shca_2,shca_3}
    export ROCSHMEM_TOPO_FILE_FORCE=${ROCSHMEM_TOPO_FILE_FORCE:-/root/topo.config} ROCSHMEM_GDA_RAIL_ONLY=1
    unset MORI_SHCA_DOORBELL_MODE
else
    export MASTER_PORT=${MASTER_PORT:-29800}
    export MORI_SHCA_DOORBELL_MODE=1 MORI_CHUNKED_SYNC_IMPL=0
    export MORI_CHUNKED_SYNC_COMBINE_MODE=l2_flush MORI_EP_LAUNCH_CONFIG_MODE=MANUAL
    export MORI_RDMA_DEVICES=${MORI_RDMA_DEVICES:-shca_0,shca_1,shca_2,shca_3}
    unset ROCSHMEM_BACKEND ROCSHMEM_GDA_PROVIDER ROCSHMEM_GDR_DISABLE_XDP
fi

run_dir=${RESULT_DIR:-"$PWD/results/${backend}_node${node_rank}"}
mkdir -p "$run_dir"
run_dir=$(realpath "$run_dir")
if find "$run_dir" -maxdepth 1 -type f \( -name 'rank*_tokens*.json' -o -name exit_code \) -print -quit | grep -q .; then
    echo "Result directory is not empty: $run_dir; choose a new RESULT_DIR." >&2
    exit 1
fi
timing=${BENCHMARK_TIMING:-graph50}
printf 'backend=%s node_rank=%s result_dir=%s timing=%s\n' \
    "$backend" "$node_rank" "$run_dir" "$timing"

if ps -eo args | grep -E 'python[^ ]* .*([/]test_low_latency.py|spawn_main|pretrain_gpt)' | grep -v -E 'grep|bash -lc'; then
    echo 'Existing GPU test/training process found; use an idle container.' >&2
    exit 1
fi
if [[ $node_rank == 0 ]]; then
    python3 -c 'import socket,os; s=socket.socket(); s.bind(("0.0.0.0",int(os.environ["MASTER_PORT"]))); s.close()'
fi
env | LC_ALL=C sort | grep -E '^(HSA_|MORI_|ROCSHMEM_|DEEPEP_|MASTER_|WORLD_SIZE|RANK|HIP_VISIBLE|NCCL_|GLOO_)' > "$run_dir/environment.txt"

if timeout --signal=TERM --kill-after=15s "${TEST_TIMEOUT:-1200}s" \
    python3 "./$backend/test_low_latency.py" --num-processes 8 \
    --hidden 7168 --num-topk 8 --num-experts 256 \
    --cur-tokens 1 16 32 64 128 --max-tokens 128 --seed 1 \
    --output-dir "$run_dir" "$@" --timing "$timing" 2>&1 | tee "$run_dir/run.log"; then
    printf '0\n' > "$run_dir/exit_code"
else
    status=$?
    printf '%s\n' "$status" > "$run_dir/exit_code"
    exit "$status"
fi
