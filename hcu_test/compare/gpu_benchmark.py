"""Shared timing method for both EP backends: Graph50 x 3."""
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
