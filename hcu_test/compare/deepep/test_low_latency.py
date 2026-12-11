"""DeepEP LL comparison benchmark: INT8 per-token, Graph50 x 3, EP16."""
import argparse
import hashlib
import sys
from pathlib import Path

import torch
import torch.distributed as dist
import deep_ep
from utils import init_dist, calc_diff, per_token_cast_pc_back

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from comparison_utils import make_inputs, expert_fixture, digest, save_result
from gpu_benchmark import bench_graph50, freeze_handle


def dequantize(recv):
    payload, scales = recv
    return per_token_cast_pc_back(
        payload.view(-1, payload.shape[-1]),
        scales.contiguous().view(-1, scales.shape[-1])).view(payload.shape)


def run_case(args, rank, world, group, buffer, inputs, n):
    identity, perf, indices, weights = (x[:n].contiguous() for x in inputs)
    routing_sha256 = hashlib.sha256(indices.cpu().numpy().tobytes()).hexdigest()

    gathered = torch.empty((world * n, args.num_topk), dtype=indices.dtype, device='cuda')
    dist.all_gather_into_tensor(gathered, indices, group=group)
    epr = args.num_experts // world
    expected_counts = torch.bincount(
        gathered.flatten(), minlength=args.num_experts)[rank * epr:(rank + 1) * epr]

    def dispatch(x):
        return buffer.low_latency_dispatch(
            x, indices, weights, args.max_tokens, args.num_experts,
            quant_type=1, quant_group_size=0, fp8_round_scale=False,
            async_finish=False, return_recv_hook=False)

    # One selected-path correctness check; it is outside timed graph replay.
    recv, counts, handle, _, _ = dispatch(identity)
    expert = dequantize(recv)
    out, _, _ = buffer.low_latency_combine(
        expert, indices, weights, handle,
        use_logfmt=False, async_finish=False, return_recv_hook=False)
    torch.cuda.synchronize()
    assert torch.equal(counts.long(), expected_counts.long()), (rank, n, 'expert counts')
    assert torch.isfinite(out).all()
    assert calc_diff(identity * weights.sum(1)[:, None], out) < 9e-4

    # Prepare a receive buffer and immutable combine metadata outside timing.
    recv, _, handle, _, _ = dispatch(perf)
    expert, reference = expert_fixture(
        dequantize(recv).shape, rank, args.num_experts, indices, weights, args.seed)
    performance_handle = freeze_handle(handle)

    def pair():
        dispatch(perf)
        combined, _, _ = buffer.low_latency_combine(
            expert, indices, weights, performance_handle,
            use_logfmt=False, async_finish=False, return_recv_hook=False)
        return combined

    check = pair()
    torch.cuda.synchronize()
    assert torch.isfinite(check).all() and calc_diff(reference, check) < 9e-4
    if rank == 0:
        print(f'[DeepEP][tokens={n}] correctness PASS routing_sha256={routing_sha256}', flush=True)

    graph50 = bench_graph50(pair, reference)
    if rank == 0:
        samples = ', '.join(f'{x:.2f}' for x in graph50['slowest_rank_samples_us'])
        print(f'[DeepEP][tokens={n}] slowest-rank samples(us)=[{samples}] '
              f'mean +/- std={graph50["slowest_rank_mean_us"]:.2f} +/- '
              f'{graph50["slowest_rank_std_us"]:.2f} us '
              f'CV={graph50["slowest_rank_cv"]:.2%}', flush=True)

    save_result({
        'backend': 'deepep', 'implementation': 'DeepEP LL',
        'layered_opt': deep_ep.Buffer.is_ll_layered_opt_enabled(world),
        'rank': rank, 'world': world, 'cur_tokens': n,
        'max_tokens': args.max_tokens, 'hidden': args.hidden,
        'experts': args.num_experts, 'topk': args.num_topk, 'seed': args.seed,
        'quant_type': 1, 'quant_group_size': 0,
        'routing_sha256': routing_sha256, 'input_sha256': digest(perf),
        'weights_sha256': digest(weights), 'deepep_path': deep_ep.__file__,
        'correctness': True, 'graph50': graph50,
    }, args.output_dir)


def worker(local_rank, local_size, args):
    rank, world, group = init_dist(local_rank, local_size)
    assert deep_ep.Buffer.is_ll_layered_opt_enabled(world), 'DeepEP layered optimization is required'
    rdma_bytes = deep_ep.Buffer.get_low_latency_rdma_size_hint(
        args.max_tokens, args.hidden, world, args.num_experts, num_topk=args.num_topk)
    buffer = deep_ep.Buffer(
        group, num_rdma_bytes=rdma_bytes, low_latency_mode=True,
        num_qps_per_rank=args.num_experts // world,
        allow_nvlink_for_low_latency_mode=True, explicitly_destroy=True,
        allow_mnnvl=False, enable_combine_overlap=False)
    inputs = make_inputs(args, rank)
    try:
        for n in args.cur_tokens:
            run_case(args, rank, world, group, buffer, inputs, n)
            torch.cuda.synchronize()
            dist.barrier(group=group)
    finally:
        buffer.destroy()
        dist.barrier()
        dist.destroy_process_group()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name, default in [('num-processes', 8), ('max-tokens', 128),
                          ('hidden', 7168), ('num-experts', 256),
                          ('num-topk', 8), ('seed', 1)]:
        p.add_argument('--' + name, type=int, default=default)
    p.add_argument('--cur-tokens', type=int, nargs='+', default=[1, 16, 32, 64, 128])
    p.add_argument('--output-dir')
    args = p.parse_args()
    world = int(__import__('os').environ.get('WORLD_SIZE', '1')) * args.num_processes
    if args.max_tokens <= 0 or any(n <= 0 or n > args.max_tokens for n in args.cur_tokens):
        p.error('cur-tokens must be positive and <= max-tokens')
    if args.num_experts % world or args.hidden % 128 or not 0 < args.num_topk <= args.num_experts:
        p.error('experts must be divisible by world; hidden by 128; topk must be valid')
    torch.multiprocessing.spawn(worker, args=(args.num_processes, args), nprocs=args.num_processes)
