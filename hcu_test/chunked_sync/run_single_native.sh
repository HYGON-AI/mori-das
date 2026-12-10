#!/usr/bin/env bash
# InterNodeV1LLChunkedSync single-chunk performance test, Native-size shape.
# This keeps all test settings identical to run_multi_native.sh and
# changes only the runtime implementation selection.
#
# Node 0: BASE_RANK=0 MASTER_ADDR=10.41.103.8 MASTER_PORT=6768 bash run_single_native.sh
# Node 1: BASE_RANK=8 MASTER_ADDR=10.41.103.8 MASTER_PORT=6768 bash run_single_native.sh
set -eu

# The shared runner explicitly benchmarks the multi-chunk fallback, so override
# it here to exercise the public default.
export MORI_CHUNKED_SYNC_IMPL=0

echo "[mori-test] InterNodeV1LLChunkedSync default single-chunk mode enabled"
exec "$(dirname "$0")/run_multi_native.sh" "$@"
