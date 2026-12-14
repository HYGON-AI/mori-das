#!/usr/bin/env bash
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

# DeepSeek-V4.1 test size: hidden=4096, top-k=6, experts=256.
set -euo pipefail

export MODEL_NAME="deepseek_v4_1"
export HIDDEN="${HIDDEN:-4096}"
export NUM_TOPK="${NUM_TOPK:-6}"
export NUM_EXPERTS="${NUM_EXPERTS:-256}"

exec "$(dirname -- "$0")/run_chunked_sync.sh" "$@"
