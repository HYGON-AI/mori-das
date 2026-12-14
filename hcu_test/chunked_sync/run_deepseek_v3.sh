#!/usr/bin/env bash
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

# DeepSeek-V3 MoE communication size: hidden=7168, top-k=8, experts=256.
set -euo pipefail

export MODEL_NAME="deepseek_v3"
export HIDDEN="${HIDDEN:-7168}"
export NUM_TOPK="${NUM_TOPK:-8}"
export NUM_EXPERTS="${NUM_EXPERTS:-256}"

exec "$(dirname -- "$0")/run_chunked_sync.sh" "$@"
