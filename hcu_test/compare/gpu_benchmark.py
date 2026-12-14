# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

"""Shared GPU Event, Kineto, and Graph50 timing for both EP backends."""
import statistics

import torch
import torch.distributed as dist


def freeze_handle(handle):
    """Keep DeepEP combine metadata stable across repeated dispatches."""
    return tuple(value.clone() if isinstance(value, torch.Tensor) else value
                 for value in handle)


def bench_graph50(fn, reference, *, pairs_per_graph=50, replays=3):
    """Capture 50 complete D+C pairs and measure three graph replays.

    Each replay is divided by 50 first. For every replay, MAX across all
    ranks is the cluster latency sample. The returned mean/std therefore
    describe the three slowest-rank samples, not an average of rank means.
    """
    if pairs_per_graph != 50 or replays != 3:
        raise ValueError('this benchmark has a fixed Graph50 x 3 protocol')

    torch.cuda.synchronize()
    dist.barrier()
    graph = torch.cuda.CUDAGraph()
    last_output = None
    with torch.cuda.graph(graph):
        for _ in range(pairs_per_graph):
            last_output = fn()
    if not isinstance(last_output, torch.Tensor):
        raise RuntimeError('captured D+C pair must return the combine output')

    n, h = reference.shape
    final_region = last_output[:n, :h]
    final_region.fill_(float('nan'))

    local_samples = []
    slowest_samples = []
    for _ in range(replays):
        dist.barrier()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        local_us = start.elapsed_time(end) * 1000.0 / pairs_per_graph
        sample = torch.tensor(local_us, dtype=torch.float32, device='cuda')
        dist.all_reduce(sample, op=dist.ReduceOp.MAX)
        local_samples.append(local_us)
        slowest_samples.append(float(sample.item()))

    finite = torch.isfinite(final_region).all()
    expected = reference.double() + 1
    actual = final_region.double() + 1
    diff = 1 - 2 * (actual * expected).sum() / (actual.square() + expected.square()).sum()
    valid = (finite & (diff < 9e-4)).to(torch.int32)
    dist.all_reduce(valid, op=dist.ReduceOp.MIN)
    if not bool(valid.item()):
        raise RuntimeError('Graph50 replay output validation failed')

    mean_us = statistics.mean(slowest_samples)
    std_us = statistics.stdev(slowest_samples)
    return {
        'protocol': 'Graph50 x 3; per replay MAX over 16 ranks',
        'pairs_per_graph': pairs_per_graph,
        'replays': replays,
        'local_pair_samples_us': local_samples,
        'slowest_rank_samples_us': slowest_samples,
        'slowest_rank_mean_us': mean_us,
        'slowest_rank_std_us': std_us,
        'slowest_rank_cv': std_us / mean_us if mean_us else 0.0,
        'output_diff': float(diff.item()),
        'output_finite': bool(finite.item()),
    }


# The MORI comparison pins ChunkedSync impl=0 and combine_mode=l2_flush.
# DeepEP launches one layered kernel per stage, while MORI launches a pipeline.
PROFILE_KERNELS = {
    'deepep': (
        ('dispatch_ll_layered_opt',),
        ('combine_ll_layered_opt',),
    ),
    'mori': (
        ('EpDispatchCopyToStagingQuantFusedKernel', 'EpDispatchInterNodeFusedQuantChunkHcu',
         'EpDispatchRdmaRecvHCU', 'DispatchSync_v0'),
        ('CombineSync_v0', 'EpCombineInterNodeFusedQuantChunkHcu', 'EpCombineAllFusedQuantChunkHcu'),
    ),
}


def bench_event_pair(fn, iterations=50):
    torch.cuda.synchronize()
    cache = torch.empty(64_000_000, dtype=torch.int32, device='cuda')
    for _ in range(iterations):
        fn()
    cache.zero_()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iterations)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iterations)]
    for start, end in zip(starts, ends):
        start.record()
        fn()
        end.record()
    torch.cuda.synchronize()
    samples = [start.elapsed_time(end) * 1000 for start, end in zip(starts[1:], ends[1:])]
    return {'avg_us': statistics.mean(samples), 'min_us': min(samples), 'max_us': max(samples)}


def bench_profile_pair(fn, backend, iterations=30):
    schedule = torch.profiler.schedule(wait=1, warmup=0, active=1, repeat=1)
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CUDA], schedule=schedule
    ) as prof:
        for _ in range(2):
            dist.barrier()
            torch.cuda.synchronize()
            for _ in range(iterations):
                fn()
            torch.cuda.synchronize()
            prof.step()

    events = list(prof.key_averages())
    stages = {}
    for stage, kernels in zip(('dispatch', 'combine'), PROFILE_KERNELS[backend]):
        durations = {}
        for kernel in kernels:
            matched = [event for event in events if kernel in event.key]
            launches = sum(event.count for event in matched)
            if launches != iterations:
                keys = ', '.join(event.key for event in events)
                raise RuntimeError(
                    f'{backend}: expected {iterations} launches of {kernel}, found {launches}. '
                    f'Profile keys: {keys}'
                )
            total = 0.0
            for event in matched:
                device_time = getattr(event, 'device_time_total', None)
                if device_time is None:
                    device_time = event.cuda_time_total
                total += device_time
            durations[kernel] = total / launches
        stages[stage] = {'avg_us': sum(durations.values()), 'kernel_avg_us': durations}
    return stages


def benchmark_pair(fn, reference, *, timing, backend, rank, tokens, hidden, topk):
    if timing == 'graph50':
        graph = bench_graph50(fn, reference)
        if rank == 0:
            label = 'DeepEP' if backend == 'deepep' else 'MORI'
            samples = ', '.join(f'{value:.2f}' for value in graph['slowest_rank_samples_us'])
            print(
                f'[{label}][tokens={tokens}] slowest-rank samples(us)=[{samples}] '
                f'mean +/- std={graph["slowest_rank_mean_us"]:.2f} +/- '
                f'{graph["slowest_rank_std_us"]:.2f} us CV={graph["slowest_rank_cv"]:.2%}',
                flush=True,
            )
        return {'graph50': graph}

    dist.barrier()
    event = bench_event_pair(fn)
    stages = bench_profile_pair(fn, backend)
    # Common logical traffic per route: INT8 payload, one FP32 scale and
    # 16 bytes of dispatch metadata, then the BF16 combine payload.
    routes = tokens * topk
    dispatch_bytes = routes * (hidden + 4 + 16)
    combine_bytes = routes * hidden * 2
    event['gbps'] = (dispatch_bytes + combine_bytes) / (event['avg_us'] * 1000)
    dispatch, combine = stages['dispatch'], stages['combine']
    dispatch['gbps'] = dispatch_bytes / (dispatch['avg_us'] * 1000)
    combine['gbps'] = combine_bytes / (combine['avg_us'] * 1000)

    prefix = f'[rank {rank}][tokens {tokens}]'
    print(
        f'{prefix} Dispatch + combine bandwidth: {event["gbps"]:.2f} GB/s, '
        f'avg_t={event["avg_us"]:.2f} us, min_t={event["min_us"]:.2f} us, '
        f'max_t={event["max_us"]:.2f} us',
        flush=True,
    )
    print(
        f'{prefix} Dispatch bandwidth: {dispatch["gbps"]:.2f} GB/s, '
        f'avg_t={dispatch["avg_us"]:.2f} us | '
        f'Combine bandwidth: {combine["gbps"]:.2f} GB/s, avg_t={combine["avg_us"]:.2f} us',
        flush=True,
    )
    return {'event_profile': {'event': event, **stages}}
