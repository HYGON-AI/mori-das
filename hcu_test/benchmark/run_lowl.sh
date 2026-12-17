#!/usr/bin/env bash
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

set -euo pipefail

usage() {
    cat <<'USAGE'
Usage: run_lowl.sh <deepep|mori> <node-rank> [options] [-- test options]
EP16 uses two nodes, with 8 HCU workers on node 0 and 8 on node 1.

Options:
  --master-addr <ip>       Node 0 address (required)
  --master-port <port>     Rendezvous port (default: DeepEP 29700, MORI 29800)
  --socket-iface <name>    Local TCP interface (required)
  --devices <list>         Eight comma-separated HCU indices (default: 0,1,2,3,4,5,6,7)
  --rdma-devices <list>    Comma-separated SHCA device names
  --deepep-topo-file <p>   DeepEP topology file (default: /root/topo.config)
  --model <v3|v4>          Model preset (default: v3)
  --timing <event-profile|graph50>
                          Timing protocol (default: event-profile)
  --result-dir <path>      Node-specific output directory
  --help                  Show usage

Default workload: 128 tokens per rank, capacity 128, INT8 per-token.
Use -- --cur-tokens 1 16 32 64 128 --max-tokens 128 for a token sweep.
USAGE
}

fail() {
    printf 'run_lowl.sh: %s\n' "$1" >&2
    exit 2
}

if [[ ${1:-} == --help ]]; then
    usage
    exit 0
fi
if (( $# < 2 )); then
    usage >&2
    exit 2
fi

backend=$1
node_rank=$2
shift 2
case "$backend" in
    deepep) master_port=29700 ;;
    mori) master_port=29800 ;;
    *) fail "backend must be deepep or mori" ;;
esac
[[ $node_rank == 0 || $node_rank == 1 ]] || fail "node rank must be 0 or 1"

master_addr=
socket_iface=
devices=0,1,2,3,4,5,6,7
rdma_devices=shca_0,shca_1,shca_2,shca_3
topo_file=/root/topo.config
model=v3
timing=event-profile
result_dir=
while (( $# )); do
    case "$1" in
        --) shift; break ;;
        --help) usage; exit 0 ;;
        --master-addr|--master-port|--socket-iface|--devices|--rdma-devices|--deepep-topo-file|--model|--timing|--result-dir)
            [[ -n ${2:-} && $2 != --* ]] || fail "$1 requires a value"
            case "$1" in
                --master-addr) master_addr=$2 ;;
                --master-port) master_port=$2 ;;
                --socket-iface) socket_iface=$2 ;;
                --devices) devices=$2 ;;
                --rdma-devices) rdma_devices=$2 ;;
                --deepep-topo-file)
                    [[ $backend == deepep ]] || fail "--deepep-topo-file applies to DeepEP"
                    topo_file=$2
                    ;;
                --model) model=$2 ;;
                --timing) timing=$2 ;;
                --result-dir) result_dir=$2 ;;
            esac
            shift 2
            ;;
        *) fail "unknown launcher option: $1 (pass test options after --)" ;;
    esac
done

[[ -n $master_addr ]] || fail "--master-addr is required"
[[ -n $socket_iface ]] || fail "--socket-iface is required"

case "$model" in
    v3) model_args=(--hidden 7168 --num-topk 8 --num-experts 256) ;;
    v4) model_args=(--hidden 4096 --num-topk 6 --num-experts 256) ;;
    *) fail "model must be v3 or v4" ;;
esac
[[ $timing == event-profile || $timing == graph50 ]] || fail "timing must be event-profile or graph50"

[[ $master_port =~ ^[1-9][0-9]{0,4}$ ]] && (( master_port <= 65535 )) ||
    fail "invalid master port: $master_port"
[[ $devices =~ ^(0|[1-9][0-9]*)(,(0|[1-9][0-9]*)){7}$ ]] ||
    fail "--devices requires eight comma-separated HCU indices"
IFS=, read -r -a gpu_list <<< "$devices"
declare -A seen_devices=()
for gpu in "${gpu_list[@]}"; do
    [[ ! ${seen_devices[$gpu]+present} ]] || fail "device $gpu appears more than once"
    seen_devices[$gpu]=1
done

for arg in "$@"; do
    case "$arg" in
        --num-p*|--out*|--ti*) fail "set timing and result directory as launcher options; EP16 fixes the worker count" ;;
    esac
done

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
result_dir=$(realpath -m -- "${result_dir:-results/${backend}_${model}_ep16_${timing}_node${node_rank}}")
if [[ $backend == deepep ]]; then
    topo_file=$(realpath -m -- "$topo_file")
fi

export MASTER_ADDR="$master_addr" MASTER_PORT="$master_port"
export MORI_TEST_SOCKET_IFNAME="$socket_iface"
export HIP_VISIBLE_DEVICES="$devices" RESULT_DIR="$result_dir"
export ROCSHMEM_ALLOWED_IBV_DEVICES="$rdma_devices" ROCSHMEM_TOPO_FILE_FORCE="$topo_file"
export MORI_RDMA_DEVICES="$rdma_devices"
export BENCHMARK_TIMING="$timing"

exec bash "$script_dir/../compare/run_compare.sh" "$backend" "$node_rank" \
    "${model_args[@]}" --cur-tokens 128 --max-tokens 128 "$@"
