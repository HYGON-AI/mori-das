#!/bin/bash
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

# Classify the selected HIP SDK by its .dtk_version marker.
#
# Output:
#   dtk    the SDK root contains a .dtk_version file
#   other  the SDK root has no .dtk_version file
#
# CMake, Python JIT, and shell builds share this detector.

SDK_ROOT=${1:-${ROCM_PATH:-${HIP_PATH:-/opt/rocm}}}

if [ -f "${SDK_ROOT}/.dtk_version" ]; then
    echo "dtk"
else
    echo "other"
fi
