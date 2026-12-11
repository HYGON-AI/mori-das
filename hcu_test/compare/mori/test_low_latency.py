"""Benchmark installed MORI InterNodeV1LLChunkedSync against DeepEP LL."""
import argparse
import os
import sys
from pathlib import Path

import torch
import torch.distributed as dist
from utils import init_dist, calc_diff, per_token_cast_pc_back

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from comparison_utils import make_inputs, expert_fixture, digest, save_result
from gpu_benchmark import bench_graph50


def dequantize(recv):
    payload, scales = recv
    return per_token_cast_pc_back(
        payload.view(-1, payload.shape[-1]),
        scales.contiguous().view(-1, scales.shape[-1])).view(payload.shape)


def worker(local_rank, local_size, args):
    rank, world, pg = init_dist(local_rank, local_size)
    import mori
    from mori.ops import EpDispatchCombineConfig, EpDispatchCombineOp, EpDispatchCombineKernelType

    group_name = dist.distributed_c10d._get_process_group_name(pg)
    mori.shmem.shmem_torch_process_group_init(group_name)
    cfg = EpDispatchCombineConfig(
        data_type=torch.bfloat16, rank=rank, world_size=world,
        hidden_dim=args.hidden, scale_dim=1, scale_type_size=4,
        max_token_type_size=2, max_num_inp_token_per_rank=args.max_tokens,
        num_experts_per_rank=args.num_experts // world, num_experts_per_token=args.num_topk,
        block_num=args.block_num, rdma_block_num=args.rdma_block_num,
        warp_num_per_block=8, num_qp_per_pe=4, gpu_per_node=local_size,
        kernel_type=EpDispatchCombineKernelType.InterNodeV1LLChunkedSync,
        dispatch_quant_type='int8',
        chunk_size=32, combine_zero_copy=False)
    op = EpDispatchCombineOp(cfg)
    inputs = make_inputs(args, rank)
    completed = False
    try:
        for n in args.cur_tokens:
            identity, perf, indices64, weights = (x[:n].contiguous() for x in inputs)
            indices = indices64.to(torch.int32)
            gathered = torch.empty((world*n, args.num_topk), dtype=torch.int64, device='cuda')
            dist.all_gather_into_tensor(gathered, indices64, group=pg)
            epr = args.num_experts // world
            expected = torch.bincount(gathered.flatten(), minlength=args.num_experts)[rank*epr:(rank+1)*epr]

            def dispatch(x):
                return op.dispatch_standard_moe(input=x, scales=None, weights=weights, indices=indices)

            for x in (identity, perf):
                recv, counts, src, layout = dispatch(x)
                expert = dequantize(recv)
                torch.cuda.synchronize()
                assert torch.equal(counts.long(), expected), (rank, n, 'expert counts')
                all_x = torch.empty((world*n, args.hidden), dtype=x.dtype, device='cuda')
                dist.all_gather_into_tensor(all_x, x, group=pg)
                for i in range(epr):
                    count = counts[i].item()
                    if not count:
                        continue
                    sources = src[i, :count].long()
                    source_rank = sources // args.max_tokens
                    token = sources % args.max_tokens
                    assert ((sources >= 0) & (source_rank < world) & (token < n)).all()
                    assert torch.unique(sources).numel() == count
                    assert (gathered[source_rank*n + token] == rank*epr+i).any(1).all()
                    assert calc_diff(all_x[source_rank*n + token], expert[i, :count]) < 9e-4
                combine_input = op.get_standard_moe_combine_input_buffer(torch.bfloat16, args.hidden)
                combine_input.copy_(expert)
                out = op.combine_standard_moe(input=combine_input, indices=indices, weights=weights)[:n]
                torch.cuda.synchronize()
                assert torch.isfinite(out).all() and calc_diff(x * weights.sum(1)[:, None], out) < 9e-4

            # Keep the prepared expert output independent of receive row order.
            expert, reference = expert_fixture(expert.shape, rank, args.num_experts, indices64, weights, args.seed)
            combine_input.copy_(expert)

            def pair():
                dispatch(perf)
                return op.combine_standard_moe(input=combine_input, indices=indices, weights=weights)[:n]

            out = pair()
            torch.cuda.synchronize()
            assert torch.isfinite(out).all() and calc_diff(reference, out) < 9e-4
            if rank == 0:
                print(f'[MORI][tokens={n}] correctness PASS routing_sha256={digest(indices64)}', flush=True)
            dist.barrier(group=pg)
            graph50 = bench_graph50(pair, reference)
            if rank == 0:
                samples = ', '.join(f'{x:.2f}' for x in graph50['slowest_rank_samples_us'])
                print(f'[MORI][tokens={n}] slowest-rank samples(us)=[{samples}] '
                      f'mean +/- std={graph50["slowest_rank_mean_us"]:.2f} +/- '
                      f'{graph50["slowest_rank_std_us"]:.2f} us '
                      f'CV={graph50["slowest_rank_cv"]:.2%}', flush=True)
            save_result(dict(backend='mori', implementation='InterNodeV1LLChunkedSync',
                chunked_sync_impl=int(os.environ.get('MORI_CHUNKED_SYNC_IMPL', '0')),
                combine_mode=os.environ.get('MORI_CHUNKED_SYNC_COMBINE_MODE', 'l2_flush'),
                rank=rank, world=world, cur_tokens=n, max_tokens=args.max_tokens,
                hidden=args.hidden, experts=args.num_experts, topk=args.num_topk, seed=args.seed,
                quant_type=1, quant_group_size=0,
                routing_sha256=digest(indices64), input_sha256=digest(perf), weights_sha256=digest(weights),
                mori_path=mori.__file__, correctness=True, graph50=graph50,
                block_num=args.block_num,
                rdma_block_num=args.rdma_block_num), args.output_dir)
            torch.cuda.synchronize()
            dist.barrier(group=pg)
        completed = True
    finally:
        if completed:
            torch.cuda.synchronize()
            dist.barrier(group=pg)
            del op
            mori.shmem.shmem_finalize()
            dist.destroy_process_group()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name, default in [('num-processes', 8), ('max-tokens', 128), ('hidden', 7168),
                          ('num-experts', 256), ('num-topk', 8), ('seed', 1),
                          ('block-num', 32), ('rdma-block-num', 16)]:
        p.add_argument('--'+name, type=int, default=default)
    p.add_argument('--cur-tokens', type=int, nargs='+', default=[1, 16, 32, 64, 128])
    p.add_argument('--output-dir')
    args = p.parse_args()
    import mori
    missing = [name for name in ('launch_dispatch_standard_moe', 'launch_combine_standard_moe')
               if not hasattr(mori.cpp, name)]
    if missing:
        p.error(f'Installed MORI wheel lacks {missing}; rebuild with ENABLE_STANDARD_MOE_ADAPT=ON, USE_SHCA=ON, MORI_GPU_ARCHS=gfx936')
    if args.max_tokens <= 0 or any(n <= 0 or n > args.max_tokens for n in args.cur_tokens):
        p.error('cur-tokens must be positive and <= max-tokens')
    world = int(os.environ.get('WORLD_SIZE', '1')) * args.num_processes
    if args.num_experts % world or args.hidden % 128 or not 0 < args.num_topk <= min(16,args.num_experts):
        p.error('experts must be divisible by world size; hidden by 128; topk in 1..16')
    torch.multiprocessing.spawn(worker, args=(args.num_processes, args), nprocs=args.num_processes)
