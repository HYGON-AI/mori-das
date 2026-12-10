#!/usr/bin/env bash
# InterNodeV1LLChunkedSync perf test, sized like the real accuracy model used
# by test_mori_das_single_token.py:
#   /data/models/DeepSeek-V4-Flash-0731-Channel-INT8-w8a8
#   hidden_size=4096, moe_intermediate_size=2048, n_routed_experts=256,
#   num_experts_per_tok=6, per-rank capacity=128 tokens.
# moe_intermediate_size is a DeepGEMM dimension, not a MoRI op dimension, so it
# is reported here but not passed to the op.
#
# Node 0: BASE_RANK=0 MASTER_ADDR=10.41.103.8 MASTER_PORT=6768 bash run_multi_v4_flash.sh
# Node 1: BASE_RANK=8 MASTER_ADDR=10.41.103.8 MASTER_PORT=6768 bash run_multi_v4_flash.sh
set -u

export MASTER_ADDR="${MASTER_ADDR:-10.41.103.8}"
export MASTER_PORT="${MASTER_PORT:-6768}"
export NUM_NODES="${NUM_NODES:-2}"

export MORI_SHCA_DOORBELL_MODE="${MORI_SHCA_DOORBELL_MODE:-1}"
export HSA_USE_SVM="${HSA_USE_SVM:-0}"
export MORI_TEST_BLOCK_NUM="${MORI_TEST_BLOCK_NUM:-32}"
export MORI_TEST_RDMA_BLOCK_NUM="${MORI_TEST_RDMA_BLOCK_NUM:-16}"
export MORI_TEST_WARP_NUM_PER_BLOCK="${MORI_TEST_WARP_NUM_PER_BLOCK:-8}"
export MORI_TEST_CHUNK_SIZE="${MORI_TEST_CHUNK_SIZE:-32}"
export MORI_CHUNKED_SYNC_IMPL="${MORI_CHUNKED_SYNC_IMPL:-2}"
export MORI_CHUNKED_SYNC_COMBINE_MODE="${MORI_CHUNKED_SYNC_COMBINE_MODE:-l2_flush}"

base_rank="${BASE_RANK:-0}"
world_size="${WORLD_SIZE:-16}"
moe_intermediate="${MOE_INTERMEDIATE:-2048}"
max_num_tokens="${MAX_NUM_TOKENS:-128}"
num_tokens="${NUM_TOKENS:-128}"
hidden="${HIDDEN:-4096}"
num_topk="${NUM_TOPK:-6}"
num_experts="${NUM_EXPERTS:-256}"
quant_type="${QUANT_TYPE:-int8}"
group_size="${GROUP_SIZE:-0}"

log_dir="${MORI_TEST_LOG_DIR:-./log_chunkedsync_deepseek_v4_flash_size_group_${group_size}}"
mkdir -p "${log_dir}"

extra_args=()
if [[ "${CORRECTNESS_ONLY:-0}" == "1" ]]; then
  extra_args+=(--correctness-only)
fi

echo "[mori-test] size=DeepSeek-V4-Flash(4096/${moe_intermediate}/6/256) base_rank=${base_rank} world_size=${world_size} num_tokens=${num_tokens} max_num_tokens=${max_num_tokens}"
echo "[mori-test] quant_type=${quant_type} group_size=${group_size} implementation=${MORI_CHUNKED_SYNC_IMPL} combine_mode=${MORI_CHUNKED_SYNC_COMBINE_MODE} chunk_size=${MORI_TEST_CHUNK_SIZE}"

pids=()
for ((local_rank = 0; local_rank < 8; ++local_rank)); do
  rank=$((base_rank + local_rank))
  python ./test_chunked_sync.py \
    --rank "${rank}" --world-size "${world_size}" \
    --quant-type "${quant_type}" --group-size "${group_size}" \
    --hidden "${hidden}" --num-tokens "${num_tokens}" \
    --max-num-tokens "${max_num_tokens}" \
    --num-topk "${num_topk}" --num-experts "${num_experts}" \
    "${extra_args[@]}" \
    > "${log_dir}/proc_${rank}.log" 2>&1 &
  pids+=("$!")
done

status=0
for pid in "${pids[@]}"; do
  wait "${pid}" || status=$?
done
exit "${status}"
