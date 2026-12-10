#!/bin/bash
# Classify the selected HIP SDK from its own version metadata.
#
# Output:
#   dtk    HIP_VERSION_GITBRANCH starts with "dtk-"
#   other  any other readable HIP SDK metadata
#
# A missing or unreadable hip_version.h is an error, not an implicit non-DTK
# result.  Callers use the same helper so CMake, Python JIT, and shell builds do
# not disagree about which compatibility path is active.

set -e

SDK_ROOT=${1:-${ROCM_PATH:-${HIP_PATH:-/opt/rocm}}}
VERSION_HEADER="${SDK_ROOT}/include/hip/hip_version.h"

if [ ! -r "$VERSION_HEADER" ]; then
    echo "Error: cannot read HIP SDK metadata: $VERSION_HEADER" >&2
    exit 2
fi

BRANCH=$(
    sed -n 's/^[[:space:]]*#[[:space:]]*define[[:space:]]\+HIP_VERSION_GITBRANCH[[:space:]]\+"\([^"]*\)".*/\1/p' \
        "$VERSION_HEADER" | head -n 1
)

case "$BRANCH" in
    dtk-*) echo "dtk" ;;
    *)     echo "other" ;;
esac
