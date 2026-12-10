import argparse
import random
import torch
import torch.distributed as dist
from functools import partial
from typing import Optional
import os
import sys
import time

import mori
from utils import init_dist, bench, calc_diff, suppress_stdout_stderr

# InterNodeV1LLChunkedSync runs an integrated Dispatch/Combine pipeline.  The
# dispatch side is four kernels (staging quant, chunk send, RDMA recv, local
# barrier); the default L2-flush combine side is three kernels (local barrier,
# cross-node chunk combine, final reduce). copy_to_uncached inserts one copy
# kernel before the barrier. Names are matched as profiler-key substrings.
CHUNKED_SYNC_KERNELS = (
    "EpDispatchCopyToStagingQuantFusedKernel",
    "EpDispatchInterNodeFusedQuantChunkHcu",
    "EpDispatchRdmaRecvHCU",
    "DispatchSync_v0",
    "CombineSync_v0",
    "EpCombineInterNodeFusedQuantChunkHcu",
    "EpCombineAllFusedQuantChunkHcu",
)
CHUNKED_SYNC_DISPATCH_KERNEL_COUNT = 4

BF16_NATIVE_KERNELS = (
    "EpDispatchCopyToStagingBf16Hcu",
    "EpDispatchInterNodeV1KernelLowLatencyBf16Hcu",
    "EpDispatchConvertDispatchOutputBf16NoScale",
    "EpCombineConvertCombineInputBf16Hcu",
    "EpCombineSyncBarrierBf16Hcu",
    "EpCombineInterNodeV1KernelLowLatencyBf16Hcu",
    "EpCombineAllBf16Hcu",
)
BF16_NATIVE_DISPATCH_KERNEL_COUNT = 3


def profile_chunked_sync_kernels(fn, kernel_names=CHUNKED_SYNC_KERNELS, num_tests=30):
    """Profile one dispatch+combine iteration and return per-kernel seconds.

    Unlike utils.bench_kineto, a missing or duplicated kernel name does not
    abort the run: the entry becomes None and the caller reports it.  This
    keeps a kernel rename from turning a bandwidth run into a hard failure.
    """
    debug = os.getenv('MORI_PROFILE_DEBUG', '0') not in ('', '0')
    with suppress_stdout_stderr():
        schedule = torch.profiler.schedule(wait=1, warmup=0, active=1, repeat=1)
        with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CUDA],
                schedule=schedule) as prof:
            for _ in range(2):
                # A large GEMM plus a collective aligns the launch streams so
                # per-kernel timings are not skewed by CPU launch imbalance.
                lhs = torch.randn((8192, 8192), dtype=torch.float, device='cuda')
                rhs = torch.randn((8192, 8192), dtype=torch.float, device='cuda')
                lhs @ rhs
                dist.all_reduce(torch.ones(1, dtype=torch.float, device='cuda'))
                for _ in range(num_tests):
                    fn()
                torch.cuda.synchronize()
                prof.step()

    if debug:
        print(prof.key_averages().table(
            sort_by='cuda_time_total', max_name_column_width=300), flush=True)

    events = list(prof.key_averages())
    durations = []
    for name in kernel_names:
        matched = [event for event in events if name in event.key]
        if not matched:
            print(f"[profile] WARNING: kernel {name} not found in profile", flush=True)
            durations.append(None)
            continue
        total_us = 0.0
        for event in matched:
            value = getattr(event, 'device_time_total', None)
            if value is None:
                value = getattr(event, 'cuda_time_total', None)
            # device_time_total is summed over every launch in the profiling
            # window; divide by the call count to report one iteration.
            count = getattr(event, 'count', None) or 1
            total_us += float(value or 0.0) / float(count)
        if len(matched) > 1:
            print(f"[profile] NOTE: kernel {name} matched {len(matched)} keys, "
                  f"summed", flush=True)
        durations.append(total_us / 1e6)
    return durations

def env_flag(name: str, default: str = "0") -> bool:
    return os.getenv(name, default).lower() not in ("", "0", "false", "off", "no")

def init_mori_shmem_from_torch_group(group, default_group_name: str = "mori_ep_group") -> str:
    group_name = torch.distributed.distributed_c10d._get_process_group_name(group)
    if group_name == "None":
        group_name = default_group_name
        try:
            torch.distributed.distributed_c10d._register_process_group(group_name, group)
        except RuntimeError as exc:
            if "already registered" not in str(exc):
                raise

    group_rank = dist.get_rank(group)
    group_world_size = dist.get_world_size(group)
    try:
        src_rank = dist.distributed_c10d.get_global_rank(group, 0)
    except AttributeError:
        src_rank = dist.get_global_rank(group, 0)

    print(
        f"[MORI test shmem init begin] global_rank={dist.get_rank()} "
        f"group_rank={group_rank} group_world_size={group_world_size} "
        f"group_name={group_name} src_global_rank={src_rank}",
        flush=True,
    )
    mori.shmem.shmem_torch_process_group_init(group_name)
    print(
        f"[MORI test shmem init end] global_rank={dist.get_rank()} "
        f"group_rank={group_rank} group_name={group_name}",
        flush=True,
    )
    return group_name

def str_to_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).lower() not in ("", "0", "false", "off", "no")

def align_up(x, y):
    return (x + y - 1) // y * y

# unquant func
def per_token_cast_back_generic(
                                x: torch.Tensor,
                                x_scales: Optional[torch.Tensor],
                                quant_type: str,
                                group_size: int):
    if x.numel() == 0 or quant_type == "bf16" or x_scales is None:
        return x.to(torch.bfloat16)

    assert x.dim() == 2
    m, n = x.shape
    aligned_n = align_up(n, group_size)

    x_padded = torch.nn.functional.pad(x.float(), (0, aligned_n - n), mode='constant', value=0)
    x_fp32_padded = x_padded.view(x.size(0), -1, group_size)

    if x_scales.dtype == torch.int:
        x_scales = x_scales.view(dtype=torch.uint8).to(torch.int) << 23
        x_scales = x_scales.view(dtype=torch.float)

    x_scales = x_scales.view(x.size(0), -1, 1)
    return (x_fp32_padded * x_scales).view(x_padded.shape).to(torch.bfloat16)[:, :n].contiguous()


def correctness_threshold(quant_type: str) -> float:
    # BF16 Combine performs a different accumulation order across nodes; keep
    # its tolerance separate from the exact BF16 Dispatch comparison above.
    return 5e-5 if quant_type == "bf16" else 9e-4


def dequantize_dispatch_output(
        packed_recv_x, hidden: int, quant_type: str, group_size: int) -> torch.Tensor:
    if not isinstance(packed_recv_x, tuple):
        return packed_recv_x.clone()

    recv_payload, recv_scales = packed_recv_x
    scale_dim = hidden // group_size
    return per_token_cast_back_generic(
        recv_payload.view(-1, hidden),
        recv_scales.view(-1, scale_dim),
        quant_type,
        group_size,
    ).view(recv_payload.shape)


def test_main(
                num_tokens: int,
                max_num_tokens: int,
                hidden: int,
                num_experts: int,
                num_topk: int,
                rank: int,
                num_ranks: int,
                group: dist.ProcessGroup,
                moriOp: mori.ops.EpDispatchCombineOp,
                quant_type: str,
                group_size: int,
                combine_zero_copy: bool,
                correctness_only: bool = False,
                seed: int = 0):

    torch.manual_seed(seed + rank)
    random.seed(seed + rank)

    assert num_experts % num_ranks == 0
    assert hidden > 128
    num_local_experts = num_experts // num_ranks

    rank_offset = 128
    assert num_ranks - rank_offset < 257, 'Too many ranks (exceeding test precision limit)'

    # Make test Data
    x = torch.ones((num_tokens, hidden), dtype=torch.bfloat16, device='cuda') * (rank - rank_offset)
    x[:, -128:] = torch.arange(num_tokens, device='cuda').to(torch.bfloat16).view(-1, 1)
    scores = torch.randn((num_tokens, num_experts), dtype=torch.float32, device='cuda').abs() + 1
    topk_idx = torch.topk(scores, num_topk, dim=-1, largest=True, sorted=True)[1].to(torch.int32)
    topk_weights = torch.randn((num_tokens, num_topk), dtype=torch.float32, device='cuda').abs()

    packed_recv_x, packed_recv_count, packed_recv_src_info, packed_recv_layout_range = \
        moriOp.dispatch_standard_moe(
            input=x,
            scales=None,
            weights=topk_weights,
            indices=topk_idx,
        )

    torch.cuda.synchronize()
    dist.barrier()

    simulated_gemm_x = dequantize_dispatch_output(
        packed_recv_x, hidden, quant_type, group_size)

    all_topk_idx = torch.empty((num_ranks, num_tokens, num_topk), dtype=topk_idx.dtype, device='cuda')
    dist.all_gather_into_tensor(all_topk_idx, topk_idx, group=group)

    local_errors = 0
    int_mask = (1 << 32) - 1
    dispatch_threshold = correctness_threshold(quant_type)

    for i in range(num_local_experts):
        expert_id = rank * num_local_experts + i
        num_valid_tokens = packed_recv_count[i].item()
        expected_tokens = (all_topk_idx == expert_id).sum().item()
        if num_valid_tokens != expected_tokens:
            print(f"❌ [Rank {rank}] token count mismatch! expert_id={expert_id} "
                  f"recv={num_valid_tokens} expect={expected_tokens}", flush=True)
            local_errors += 1

        if num_valid_tokens == 0:
            continue

        recv_x = simulated_gemm_x[i, :num_valid_tokens].contiguous()
        recv_src_info = packed_recv_src_info[i, :num_valid_tokens].to(torch.int64)
        recv_src_rank = torch.div(
            recv_src_info, max_num_tokens, rounding_mode='floor')
        recv_src_token_idx = recv_src_info % max_num_tokens
        src_info_valid = ((recv_src_info >= 0) &
                          (recv_src_rank < num_ranks) &
                          (recv_src_token_idx < num_tokens)).all().item()
        if not src_info_valid:
            print(f"❌ [Rank {rank}] invalid recv_src_info on expert {expert_id}", flush=True)
            local_errors += 1
            continue

        routed_to_expert = (
            all_topk_idx[recv_src_rank, recv_src_token_idx] == expert_id
        ).any(dim=-1)
        if not routed_to_expert.all().item():
            print(f"❌ [Rank {rank}] recv_src_info routes an unexpected token to "
                  f"expert {expert_id}", flush=True)
            local_errors += 1
        if torch.unique(recv_src_info).numel() != num_valid_tokens:
            print(f"❌ [Rank {rank}] duplicate recv_src_info on expert {expert_id}", flush=True)
            local_errors += 1

        if packed_recv_layout_range.numel() != 0:
            recv_layout_range = packed_recv_layout_range[i]
            layout_count = (recv_layout_range & int_mask).sum().item()
            if layout_count != num_valid_tokens:
                print(f"❌ [Rank {rank}] layout count mismatch on expert {expert_id}: "
                      f"layout={layout_count} recv={num_valid_tokens}", flush=True)
                local_errors += 1
            for src_rank in range(num_ranks):
                begin = (recv_layout_range[src_rank] >> 32).item()
                count = (recv_layout_range[src_rank] & int_mask).item()
                if count and not torch.all(
                        recv_src_rank[begin:begin + count] == src_rank).item():
                    print(f"❌ [Rank {rank}] layout source range mismatch on expert "
                          f"{expert_id}, source rank {src_rank}", flush=True)
                    local_errors += 1

        expected_rank_value = (recv_src_rank - rank_offset).to(torch.bfloat16)
        expected_token_value = recv_src_token_idx.to(torch.bfloat16)
        expected_x = torch.empty_like(recv_x)
        expected_x[:, :-128] = expected_rank_value.view(-1, 1)
        expected_x[:, -128:] = expected_token_value.view(-1, 1)

        if quant_type == "bf16":
            if not torch.equal(recv_x, expected_x):
                max_diff = (recv_x.float() - expected_x.float()).abs().max().item()
                print(f"❌ [Rank {rank}] structured BF16 Dispatch mismatch on expert "
                      f"{expert_id}: max_abs_diff={max_diff}", flush=True)
                local_errors += 1
        else:
            dispatch_diff = calc_diff(expected_x, recv_x)
            if not dispatch_diff < dispatch_threshold:
                max_diff = (recv_x.float() - expected_x.float()).abs().max().item()
                print(f"❌ [Rank {rank}] structured quantized Dispatch mismatch on expert "
                      f"{expert_id}: diff={dispatch_diff}, threshold={dispatch_threshold}, "
                      f"max_abs_diff={max_diff}", flush=True)
                local_errors += 1

    total_errors = torch.tensor([local_errors], dtype=torch.int32, device='cuda')
    dist.all_reduce(total_errors, op=dist.ReduceOp.SUM, group=group)

    if total_errors.item() == 0:
        if rank == 0:
            print("✅ 全网 Dispatch 正确性验证成功！！！", flush=True)
    else:
        if rank == 0:
            print(f"❌ 全网验证失败，累计发现错误次数: {total_errors.item()}", flush=True)
        sys.exit(1)

    torch.cuda.synchronize()
    dist.barrier()

    combine_input_x = moriOp.get_standard_moe_combine_input_buffer(
                                                                    dtype=simulated_gemm_x.dtype,
                                                                    hidden_dim=simulated_gemm_x.size(-1)
                                                                )
    combine_input_x.copy_(simulated_gemm_x)


    combined_x = moriOp.combine_standard_moe(
                                            input=combine_input_x,
                                            indices=topk_idx,
                                            weights=topk_weights
                                            )[:num_tokens]

    torch.cuda.synchronize()
    dist.barrier()

    diff = calc_diff(
        x * topk_weights.masked_fill(topk_idx == -1, 0).sum(dim=1).view(-1, 1),
        combined_x,
    )
    assert torch.isnan(combined_x).sum().item() == 0

    threshold = correctness_threshold(quant_type)

    assert diff < threshold, f'Error: rank={rank} diff={diff} exceeds threshold {threshold}'


    print(f"[Rank {rank}] ✅ {quant_type.upper()} Combine 验证成功! 局部 diff: {diff:.6f}", flush=True)

    # ===================================== random input correctness test =====================================
    random_x = torch.randn(
        (num_tokens, hidden), dtype=torch.bfloat16, device='cuda') * 0.1
    random_packed_recv_x, random_packed_recv_count, random_packed_recv_src_info, \
        random_packed_recv_layout_range = moriOp.dispatch_standard_moe(
            input=random_x,
            scales=None,
            weights=topk_weights,
            indices=topk_idx,
        )

    torch.cuda.synchronize()
    dist.barrier()

    random_simulated_gemm_x = dequantize_dispatch_output(
        random_packed_recv_x, hidden, quant_type, group_size)
    all_random_x = torch.empty(
        (num_ranks, num_tokens, hidden), dtype=random_x.dtype, device='cuda')
    dist.all_gather_into_tensor(all_random_x, random_x, group=group)

    random_errors = 0
    for i in range(num_local_experts):
        expert_id = rank * num_local_experts + i
        num_valid_tokens = random_packed_recv_count[i].item()
        expected_tokens = (all_topk_idx == expert_id).sum().item()
        if num_valid_tokens != expected_tokens:
            print(f"❌ [Rank {rank}] random token count mismatch! expert_id={expert_id} "
                  f"recv={num_valid_tokens} expect={expected_tokens}", flush=True)
            random_errors += 1

        if num_valid_tokens == 0:
            continue

        recv_x = random_simulated_gemm_x[i, :num_valid_tokens].contiguous()
        recv_src_info = random_packed_recv_src_info[
            i, :num_valid_tokens].to(torch.int64)
        recv_src_rank = torch.div(
            recv_src_info, max_num_tokens, rounding_mode='floor')
        recv_src_token_idx = recv_src_info % max_num_tokens
        src_info_valid = ((recv_src_info >= 0) &
                          (recv_src_rank < num_ranks) &
                          (recv_src_token_idx < num_tokens)).all().item()
        if not src_info_valid:
            print(f"❌ [Rank {rank}] invalid random recv_src_info on expert "
                  f"{expert_id}", flush=True)
            random_errors += 1
            continue

        routed_to_expert = (
            all_topk_idx[recv_src_rank, recv_src_token_idx] == expert_id
        ).any(dim=-1)
        if not routed_to_expert.all().item():
            print(f"❌ [Rank {rank}] random recv_src_info routes an unexpected token "
                  f"to expert {expert_id}", flush=True)
            random_errors += 1
        if torch.unique(recv_src_info).numel() != num_valid_tokens:
            print(f"❌ [Rank {rank}] duplicate random recv_src_info on expert "
                  f"{expert_id}", flush=True)
            random_errors += 1

        if random_packed_recv_layout_range.numel() != 0:
            recv_layout_range = random_packed_recv_layout_range[i]
            layout_count = (recv_layout_range & int_mask).sum().item()
            if layout_count != num_valid_tokens:
                print(f"❌ [Rank {rank}] random layout count mismatch on expert "
                      f"{expert_id}: layout={layout_count} recv={num_valid_tokens}", flush=True)
                random_errors += 1
            for src_rank in range(num_ranks):
                begin = (recv_layout_range[src_rank] >> 32).item()
                count = (recv_layout_range[src_rank] & int_mask).item()
                if count and not torch.all(
                        recv_src_rank[begin:begin + count] == src_rank).item():
                    print(f"❌ [Rank {rank}] random layout source range mismatch on "
                          f"expert {expert_id}, source rank {src_rank}", flush=True)
                    random_errors += 1

        expected_x = all_random_x[
            recv_src_rank, recv_src_token_idx, :].contiguous()
        if quant_type == "bf16":
            if not torch.equal(recv_x, expected_x):
                max_diff = (recv_x.float() - expected_x.float()).abs().max().item()
                print(f"❌ [Rank {rank}] random BF16 Dispatch mismatch on expert "
                      f"{expert_id}: max_abs_diff={max_diff}", flush=True)
                random_errors += 1
        else:
            random_dispatch_diff = calc_diff(expected_x, recv_x)
            if not random_dispatch_diff < threshold:
                max_diff = (recv_x.float() - expected_x.float()).abs().max().item()
                print(f"❌ [Rank {rank}] random quantized Dispatch mismatch on expert "
                      f"{expert_id}: diff={random_dispatch_diff}, threshold={threshold}, "
                      f"max_abs_diff={max_diff}", flush=True)
                random_errors += 1

    total_random_errors = torch.tensor(
        [random_errors], dtype=torch.int32, device='cuda')
    dist.all_reduce(total_random_errors, op=dist.ReduceOp.SUM, group=group)
    if total_random_errors.item() != 0:
        if rank == 0:
            print(f"❌ 随机输入 Dispatch 验证失败，累计错误次数: "
                  f"{total_random_errors.item()}", flush=True)
        sys.exit(1)
    if rank == 0:
        print("✅ 随机输入 Dispatch 正确性验证成功！！！", flush=True)

    combine_input_x = moriOp.get_standard_moe_combine_input_buffer(
        dtype=random_simulated_gemm_x.dtype,
        hidden_dim=random_simulated_gemm_x.size(-1),
    )
    combine_input_x.copy_(random_simulated_gemm_x)

    random_combined_x = moriOp.combine_standard_moe(
        input=combine_input_x,
        indices=topk_idx,
        weights=topk_weights,
    )[:num_tokens]

    torch.cuda.synchronize()
    dist.barrier()

    random_combine_diff = calc_diff(
        random_x * topk_weights.masked_fill(
            topk_idx == -1, 0).sum(dim=1).view(-1, 1),
        random_combined_x,
    )
    assert torch.isnan(random_combined_x).sum().item() == 0
    assert random_combine_diff < threshold, (
        f'Error: rank={rank} random_combine_diff={random_combine_diff} '
        f'exceeds threshold {threshold}')
    print(f"[Rank {rank}] ✅ 随机输入 {quant_type.upper()} Combine 验证成功! "
          f"局部 diff: {random_combine_diff:.6f}", flush=True)

    # Keep DeepEP's last random case as the performance input.
    x = random_x

    if correctness_only:
        return


    def test_func(zero_copy: bool, use_fp8: bool, return_recv_hook: bool):
        packed_recv_x, packed_recv_count, packed_recv_src_info, packed_recv_layout_range = \
                        moriOp.dispatch_standard_moe(
                            input=x,
                            scales=None,
                            indices=topk_idx,      # topk_idx
                            weights=topk_weights,  # topk_weight
                        )

        combined_x = moriOp.combine_standard_moe(
                                                input=combine_input_x,
                                                indices=topk_idx,
                                                weights=topk_weights,
                                                )

    # FP8 quantization is not yet supported.
    bench_use_fp8 = False
    if quant_type != "bf16":
        bench_use_fp8 = True

    # Calculate bandwidth
    num_fp8_bytes, num_bf16_bytes = (hidden + (hidden // 128) * 4 + 16), hidden * 2
    num_dispatch_comm_bytes, num_combine_comm_bytes = 0, 0
    for i in range(num_tokens):
        num_selections = (topk_idx[i] != -1).sum().item()
        num_dispatch_comm_bytes += (num_fp8_bytes if bench_use_fp8 else num_bf16_bytes) * num_selections
        num_combine_comm_bytes += num_bf16_bytes * num_selections
    print(f'[rank {rank}] num_dispatch_comm_bytes {num_dispatch_comm_bytes} num_combine_comm_bytes {num_combine_comm_bytes}')

    torch.cuda.synchronize()
    dist.barrier()

    # Dispatch + combine testing
    avg_t, min_t, max_t = bench(partial(test_func, zero_copy=False, use_fp8=bench_use_fp8, return_recv_hook=False))

    torch.cuda.synchronize()
    dist.barrier()

    print(
        f'[rank {rank}] Dispatch + combine bandwidth: {(num_dispatch_comm_bytes + num_combine_comm_bytes) / 1e9 / avg_t:.2f} GB/s, '
        f'avg_t={avg_t * 1e6:.2f} us, min_t={min_t * 1e6:.2f} us, max_t={max_t * 1e6:.2f} us',
        flush=True)

    if os.getenv('MORI_TEST_SKIP_PROFILE', '0') not in ('', '0'):
        return

    # Separate profiling
    group.barrier()

    implementation = int(os.getenv("MORI_CHUNKED_SYNC_IMPL", "0"))
    if implementation not in (0, 1, 2):
        raise ValueError("MORI_CHUNKED_SYNC_IMPL must be 0, 1, or 2")
    if quant_type == "bf16":
        default_kernel_names = list(BF16_NATIVE_KERNELS)
        default_dispatch_kernel_count = BF16_NATIVE_DISPATCH_KERNEL_COUNT
    elif implementation == 1:
        default_kernel_names = [
            "EpDispatchCopyToStagingQuantFusedKernel",
            "DispatchIpcRdma",
            "DispatchSync_v0",
            *CHUNKED_SYNC_KERNELS[CHUNKED_SYNC_DISPATCH_KERNEL_COUNT:],
        ]
        default_dispatch_kernel_count = 3
    else:
        default_kernel_names = list(CHUNKED_SYNC_KERNELS)
        default_dispatch_kernel_count = CHUNKED_SYNC_DISPATCH_KERNEL_COUNT
    if quant_type != "bf16" and os.getenv(
            "MORI_CHUNKED_SYNC_COMBINE_MODE",
            "l2_flush").strip().lower() == "copy_to_uncached":
        default_kernel_names.insert(
            default_dispatch_kernel_count,
            "Bf16PackedValidRowCopyKernel")
    kernel_names = tuple(
        name.strip()
        for name in os.getenv(
            'MORI_TEST_PROFILE_KERNELS', ','.join(default_kernel_names)).split(',')
        if name.strip())
    dispatch_kernel_count = int(os.getenv(
        'MORI_TEST_PROFILE_DISPATCH_KERNELS', str(default_dispatch_kernel_count)))

    torch.cuda.synchronize()
    dist.barrier()

    timings = profile_chunked_sync_kernels(
        partial(test_func, zero_copy=False, use_fp8=False, return_recv_hook=False),
        kernel_names=kernel_names,
    )

    torch.cuda.synchronize()
    dist.barrier()

    for kernel_name, timing in zip(kernel_names, timings):
        if timing is None:
            print(f"profile {kernel_name}: NOT FOUND", flush=True)
        else:
            print(f"profile {kernel_name}: {timing * 1e6:.3f} us", flush=True)

    dispatch_timings = [t for t in timings[:dispatch_kernel_count] if t is not None]
    combine_timings = [t for t in timings[dispatch_kernel_count:] if t is not None]
    if len(dispatch_timings) == dispatch_kernel_count and combine_timings:
        dispatch_total = sum(dispatch_timings)
        combine_total = sum(combine_timings)

        print(
            f'[rank {rank}] Dispatch bandwidth (total): {num_dispatch_comm_bytes / 1e9 / dispatch_total:.2f} GB/s, '
            f'avg_t={dispatch_total * 1e6:.2f} us | '
            f'Combine bandwidth (total): {num_combine_comm_bytes / 1e9 / combine_total:.2f} GB/s, '
            f'avg_t={combine_total * 1e6:.2f} us',
            flush=True)
    else:
        print('[profile] skip Dispatch/Combine totals: not all kernels were found; '
              'set MORI_TEST_PROFILE_KERNELS to match the current symbols', flush=True)

def test_loop(rank: int, world_size: int, args: argparse.Namespace):
    num_nodes = int(os.getenv('NUM_NODES', 1))
    local_rank = rank % (world_size // num_nodes)

    rank, num_ranks, group = init_dist(rank, local_rank, world_size)

    num_tokens, hidden = args.num_tokens, args.hidden
    max_num_tokens = args.max_num_tokens
    num_topk, num_experts = args.num_topk, args.num_experts
    block_num = int(os.getenv('MORI_TEST_BLOCK_NUM', '32'))
    rdma_block_num = int(os.getenv('MORI_TEST_RDMA_BLOCK_NUM', '16'))
    warp_num_per_block = int(os.getenv('MORI_TEST_WARP_NUM_PER_BLOCK', '8'))

    if num_tokens <= 0 or num_tokens > max_num_tokens:
        raise ValueError(
            f"num_tokens must satisfy 0 < num_tokens <= max_num_tokens, got "
            f"{num_tokens} and {max_num_tokens}")
    if block_num <= 0 or rdma_block_num <= 0 or rdma_block_num >= block_num:
        raise ValueError(
            f"block configuration must satisfy 0 < rdma_block_num < block_num, got "
            f"block_num={block_num}, rdma_block_num={rdma_block_num}")
    if local_rank == 0:
        print(
            f"[launch config rank={rank} local_rank={local_rank}] "
            f"block_num={block_num}, rdma_block_num={rdma_block_num}, "
            f"warp_num_per_block={warp_num_per_block}", flush=True)


    # group_name = torch.distributed.distributed_c10d._get_process_group_name(group)
    # if group_name == "None":
    #     group_name = "mori_ep_group"
    #     try:
    #         torch.distributed.distributed_c10d._register_process_group(group_name, group)
    #     except RuntimeError:
    #         pass

    # # 1. Initialize shmem (required before any EP operations)
    # mori.shmem.shmem_torch_process_group_init(group_name)

    init_mori_shmem_from_torch_group(group)


    quant_type = args.quant_type.lower()

    group_size = hidden if args.group_size == 0 else args.group_size

    # 2. Configure
    torch_type = torch.bfloat16
    token_size = 2

    dispatchQuantType = "none"
    if quant_type == "bf16":
        scale_dim = 0
        scale_type_size = 0
    elif quant_type == "int8":
        scale_dim = hidden // group_size
        scale_type_size = 4
        dispatchQuantType = "int8"
    elif quant_type == "fp8_e4m3":
        scale_dim = hidden // group_size
        scale_type_size = 4
        dispatchQuantType = "fp8_e4m3"
    elif quant_type == "fp8_ue8m0":
        scale_dim = hidden // group_size
        scale_type_size = 4
        dispatchQuantType = "fp8_ue8m0"
    elif quant_type == "fp8_e5m2":
        scale_dim = hidden // group_size
        scale_type_size = 4
        dispatchQuantType = "fp8_e5m2"
    else:
        raise ValueError(f"Unknown quant type: {quant_type}")

    chunk_size = int(os.getenv("MORI_TEST_CHUNK_SIZE", "32"))
    if chunk_size != 32:
        raise ValueError(
            "InterNodeV1LLChunkedSync requires chunk_size == 32, got "
            f"{chunk_size}")
    combine_mode = os.getenv("MORI_CHUNKED_SYNC_COMBINE_MODE", "l2_flush").strip().lower()
    valid_combine_modes = {"l2_flush", "copy_to_uncached", "uncached"}
    if combine_mode not in valid_combine_modes:
        raise ValueError(
            "MORI_CHUNKED_SYNC_COMBINE_MODE must be one of "
            f"{sorted(valid_combine_modes)}, got {combine_mode!r}")
    combine_zero_copy = combine_mode == "uncached"
    if local_rank == 0:
        env_keys = (
            "HSA_DISABLE_CACHE",
            "MORI_TEST_WARP_NUM_PER_BLOCK",
            "MORI_TEST_CHUNK_SIZE",
        )
        env_desc = ", ".join(f"{key}={os.getenv(key, '<unset>')}" for key in env_keys)
        print(
            f"[launch config rank={rank} local_rank={local_rank}] "
            f"chunk_size={chunk_size}, "
            f"combine_mode={combine_mode}, combine_zero_copy={combine_zero_copy}, "
            f"env: {env_desc}",
            flush=True,
        )

    # This directory is dedicated to ChunkedSync; environment variables cannot
    # silently switch the benchmark back to Native/Chunked.
    kernel_type = mori.ops.EpDispatchCombineKernelType.InterNodeV1LLChunkedSync
    if local_rank == 0:
        print(f"[launch config rank={rank}] kernel_type=InterNodeV1LLChunkedSync",
              flush=True)

    config = mori.ops.EpDispatchCombineConfig(
        data_type=torch_type,
        rank=rank,
        world_size=world_size,
        hidden_dim=hidden,
        scale_dim=scale_dim,
        scale_type_size=scale_type_size,
        max_token_type_size=token_size,
        max_num_inp_token_per_rank=max_num_tokens,
        num_experts_per_rank=num_experts // num_ranks,
        num_experts_per_token=num_topk,
        block_num=block_num,
        rdma_block_num=rdma_block_num,
        warp_num_per_block=warp_num_per_block,
        num_qp_per_pe=4,
        kernel_type=kernel_type,
        dispatch_quant_type=dispatchQuantType,
        chunk_size=chunk_size,
        combine_zero_copy=combine_zero_copy,
    )

    # 3. Create operator
    moriOp = mori.ops.EpDispatchCombineOp(config)

    # 4. Use operator
    test_main(
                num_tokens,
                max_num_tokens,
                hidden,
                num_experts,
                num_topk,
                rank,
                num_ranks,
                group,
                moriOp,
                quant_type,
                group_size,
                combine_zero_copy,
                correctness_only=args.correctness_only,
                seed=1)

    dist.barrier()
    dist.destroy_process_group()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Test the InterNodeV1LLChunkedSync standard MoE path')
    parser.add_argument('--num-tokens', type=int, default=128)
    parser.add_argument('--max-num-tokens', type=int, default=128,
                        help='Handle capacity. May be larger than --num-tokens to test partial chunks')
    parser.add_argument('--hidden', type=int, default=7168)
    parser.add_argument('--num-topk', type=int, default=8)
    parser.add_argument('--num-experts', type=int, default=256)


    parser.add_argument('--quant-type', type=str, default='int8',
                        choices=['bf16', 'int8', 'fp8_e4m3', 'fp8_ue8m0', 'fp8_e5m2'],
                        help='Choose dispatch data type for MoE routing communication')
    parser.add_argument('--group-size', type=int, default=0, choices=[0, 128],
                        help='Group size for quantization. Set to 0 to auto-match hidden_dim (Per-Token layout)')
    parser.add_argument('--correctness-only', action='store_true',
                        help='Run structured and random correctness checks, then exit before benchmarks')
    parser.add_argument('--combine-zero-copy', type=str_to_bool, default=False,
                        help='Whether DeepGEMM writes directly into uncached combine input buffer')

    parser.add_argument('--allow-mnnvl', action="store_true")
    parser.add_argument('--disable-nvlink', action='store_true')
    parser.add_argument("--pressure-test", action='store_true')
    parser.add_argument("--shrink-test", action='store_true')
    parser.add_argument('--use-logfmt', action='store_true')

    parser.add_argument('--rank', type=int, required=True, help='Rank of the current process')
    parser.add_argument('--world-size', type=int, required=True)

    args = parser.parse_args()
    test_loop(args.rank, args.world_size, args)
