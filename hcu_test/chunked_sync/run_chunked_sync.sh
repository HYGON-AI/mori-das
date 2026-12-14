#!/usr/bin/env bash
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

# Shared two-node runner. Prefer run_deepseek_v3.sh or run_deepseek_v4_1.sh.
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

: "${MODEL_NAME:?MODEL_NAME must be set by a model-size wrapper}"
: "${HIDDEN:?HIDDEN must be set by a model-size wrapper}"
: "${NUM_TOPK:?NUM_TOPK must be set by a model-size wrapper}"
: "${NUM_EXPERTS:?NUM_EXPERTS must be set by a model-size wrapper}"

export MASTER_ADDR="${MASTER_ADDR:-10.211.9.32}"
export MASTER_PORT="${MASTER_PORT:-6768}"
export NUM_NODES="${NUM_NODES:-2}"
export HSA_USE_SVM="${HSA_USE_SVM:-0}"
export MORI_SHCA_DOORBELL_MODE="${MORI_SHCA_DOORBELL_MODE:-1}"
export MORI_RDMA_DEVICES="${MORI_RDMA_DEVICES:-shca_0,shca_1,shca_2,shca_3}"

base_rank="${BASE_RANK:-0}"
world_size="${WORLD_SIZE:-16}"
local_size="${LOCAL_SIZE:-8}"
max_num_tokens="${MAX_NUM_TOKENS:-128}"
num_tokens="${NUM_TOKENS:-128}"
quant_type="${QUANT_TYPE:-int8}"
group_size="${GROUP_SIZE:-0}"

if [[ "$base_rank" != 0 && "$base_rank" != 8 ]]; then
  echo "BASE_RANK must be 0 or 8 for the default two-node EP16 layout" >&2
  exit 2
fi
if [[ "$world_size" -ne 16 || "$local_size" -ne 8 || "${NUM_NODES}" -ne 2 ]]; then
  echo "This runner requires NUM_NODES=2, WORLD_SIZE=16 and LOCAL_SIZE=8" >&2
  exit 2
fi
if ! [[ "$num_tokens" =~ ^[0-9]+$ && "$max_num_tokens" =~ ^[0-9]+$ ]] || \
   ((num_tokens <= 0 || num_tokens > max_num_tokens)); then
  echo "NUM_TOKENS must satisfy 0 < NUM_TOKENS <= MAX_NUM_TOKENS" >&2
  exit 2
fi

# Leave both variables absent by default so the library's public defaults are
# exercised. Supplying either variable explicitly selects a diagnostic path.
implementation="${MORI_CHUNKED_SYNC_IMPL:-default(0)}"
combine_mode="${MORI_CHUNKED_SYNC_COMBINE_MODE:-default(l2_flush)}"
if [[ -v MORI_CHUNKED_SYNC_IMPL ]]; then
  [[ "$MORI_CHUNKED_SYNC_IMPL" =~ ^[012]$ ]] || {
    echo "MORI_CHUNKED_SYNC_IMPL must be 0, 1 or 2" >&2; exit 2;
  }
  export MORI_CHUNKED_SYNC_IMPL
fi
if [[ -v MORI_CHUNKED_SYNC_COMBINE_MODE ]]; then
  case "$MORI_CHUNKED_SYNC_COMBINE_MODE" in
    l2_flush|copy_to_uncached|uncached) ;;
    *) echo "Invalid MORI_CHUNKED_SYNC_COMBINE_MODE" >&2; exit 2 ;;
  esac
  export MORI_CHUNKED_SYNC_COMBINE_MODE
fi

# Keep the previous environment variable as a fallback for existing launchers.
if [[ "${CHECK_HCU_IDLE:-${CHECK_DCU_IDLE:-1}}" == 1 ]]; then
  if ps -eo args | grep -E 'test_chunked_sync.py|test_low_latency.py|spawn_main|pretrain_gpt' | grep -v grep; then
    echo "Existing HCU test or training process found" >&2
    exit 20
  fi
  preflight_file=$(mktemp)
  trap 'rm -f "$preflight_file"' EXIT
  hy-smi | tee "$preflight_file"
  awk '$1 ~ /^[0-7]$/ {
         v=$6; u=$7; gsub(/%/, "", v); gsub(/%/, "", u);
         if (v+0 > 0 || u+0 > 0) busy=1
       }
       END {exit busy}' "$preflight_file" || {
    echo "HCU memory or compute units are in use" >&2
    exit 21
  }
fi

log_root="${MORI_TEST_LOG_DIR:-./logs/${MODEL_NAME}}"
mkdir -p "$log_root"

extra_args=()
if [[ "${CORRECTNESS_ONLY:-0}" == 1 ]]; then
  extra_args+=(--correctness-only)
fi

echo "[mori-test] model=${MODEL_NAME} hidden=${HIDDEN} topk=${NUM_TOPK} experts=${NUM_EXPERTS}"
echo "[mori-test] cur_tokens=${num_tokens} max_tokens=${max_num_tokens} quant=${quant_type} group_size=${group_size}"
echo "[mori-test] kernel=InterNodeV1LLChunkedSync impl=${implementation} combine=${combine_mode}"

case_dir="${log_root}/tokens_${num_tokens}"
mkdir -p "$case_dir"
echo "[mori-test] start cur_tokens=${num_tokens} port=${MASTER_PORT} logs=${case_dir}"

pids=()
status=0
for ((local_rank = 0; local_rank < local_size; ++local_rank)); do
  rank=$((base_rank + local_rank))
  python3 -u ./test_chunked_sync.py \
    --rank "$rank" --world-size "$world_size" \
    --quant-type "$quant_type" --group-size "$group_size" \
    --hidden "$HIDDEN" --num-tokens "$num_tokens" \
    --max-num-tokens "$max_num_tokens" \
    --num-topk "$NUM_TOPK" --num-experts "$NUM_EXPERTS" \
    "${extra_args[@]}" \
    > "${case_dir}/rank_${rank}.log" 2>&1 &
  pids+=("$!")
done
for pid in "${pids[@]}"; do
  wait "$pid" || status=$?
done
if ((status != 0)); then
  echo "[mori-test] FAILED cur_tokens=${num_tokens}; inspect ${case_dir}" >&2
  exit "$status"
fi

echo "[mori-test] PASS cur_tokens=${num_tokens}"
grep -E 'Dispatch \+ combine bandwidth|Dispatch bandwidth \(total\)' \
  "${case_dir}/rank_${base_rank}.log" || true
