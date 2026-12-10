#!/usr/bin/env bash
# InterNodeV1LLChunkedSync single-chunk performance test.
#
# This wrapper deliberately reuses the multi-chunk DeepSeek-V4-Flash test
# entrypoint, so topology, model shape, correctness checks, and profiler
# accounting remain identical.  The only path selection difference is the
# runtime switch below.
#
# Node 0: BASE_RANK=0 MASTER_ADDR=10.41.103.8 MASTER_PORT=6768 bash run_single_v4_flash.sh
# Node 1: BASE_RANK=8 MASTER_ADDR=10.41.103.8 MASTER_PORT=6768 bash run_single_v4_flash.sh
set -eu

# Force the dedicated single-chunk implementation.  Do not use a default here:
# this entrypoint must never silently fall back to the multi-chunk path.
export MORI_CHUNKED_SYNC_IMPL=0

echo "[mori-test] InterNodeV1LLChunkedSync default single-chunk mode enabled"
exec "$(dirname "$0")/run_multi_v4_flash.sh" "$@"
