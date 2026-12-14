# Copyright (c) 2025 DeepSeek
# SPDX-License-Identifier: MIT
# Distributed test helpers adapted from DeepEP tests/utils.py.
# See the repository's THIRD_PARTY_NOTICES.md.

"""Minimal helpers for the ChunkedSync performance test."""
import inspect
import os
import sys

import numpy as np
import torch
import torch.distributed as dist


def init_dist(rank: int, local_rank: int, world_size: int):
    params = {
        # MORI bootstrap uses CPU tensors; benchmark collectives use HCU tensors.
        'backend': 'cpu:gloo,cuda:nccl',
        'init_method': (
            f"tcp://{os.getenv('MASTER_ADDR', '127.0.0.1')}:"
            f"{os.getenv('MASTER_PORT', '8361')}"),
        'world_size': world_size,
        'rank': rank,
    }
    if 'device_id' in inspect.signature(dist.init_process_group).parameters:
        params['device_id'] = torch.device(f'cuda:{local_rank}')
    dist.init_process_group(**params)
    torch.set_default_dtype(torch.bfloat16)
    torch.set_default_device('cuda')
    torch.cuda.set_device(local_rank)
    return rank, world_size, dist.new_group(list(range(world_size)))


def calc_diff(x: torch.Tensor, y: torch.Tensor):
    x, y = x.double() + 1, y.double() + 1
    return (1 - 2 * (x * y).sum() / (x.square() + y.square()).sum()).item()


def bench(fn, num_warmups: int = 50, num_tests: int = 50):
    num_warmups = int(os.getenv('MORI_BENCH_WARMUPS', num_warmups))
    num_tests = int(os.getenv('MORI_BENCH_TESTS', num_tests))
    if num_warmups < 0 or num_tests < 2:
        raise ValueError('MORI_BENCH_WARMUPS must be >= 0 and MORI_BENCH_TESTS >= 2')

    torch.cuda.synchronize()
    cache = torch.empty(int(256e6 // 4), dtype=torch.int, device='cuda')
    for _ in range(num_warmups):
        fn()
    cache.zero_()

    starts = [torch.cuda.Event(enable_timing=True) for _ in range(num_tests)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(num_tests)]
    for start, end in zip(starts, ends):
        start.record()
        fn()
        end.record()
    torch.cuda.synchronize()
    # Drop the first measured call to exclude one-time event/graph effects.
    times = np.array([start.elapsed_time(end) / 1e3
                      for start, end in zip(starts, ends)])[1:]
    return np.average(times), np.min(times), np.max(times)


class suppress_stdout_stderr:
    """Temporarily suppress noisy profiler output at file-descriptor level."""
    def __enter__(self):
        self.outnull = open(os.devnull, 'w')
        self.errnull = open(os.devnull, 'w')
        self.stdout_fd = sys.stdout.fileno()
        self.stderr_fd = sys.stderr.fileno()
        self.saved_stdout = os.dup(self.stdout_fd)
        self.saved_stderr = os.dup(self.stderr_fd)
        self.old_stdout, self.old_stderr = sys.stdout, sys.stderr
        os.dup2(self.outnull.fileno(), self.stdout_fd)
        os.dup2(self.errnull.fileno(), self.stderr_fd)
        sys.stdout, sys.stderr = self.outnull, self.errnull
        return self

    def __exit__(self, *_):
        sys.stdout, sys.stderr = self.old_stdout, self.old_stderr
        os.dup2(self.saved_stdout, self.stdout_fd)
        os.dup2(self.saved_stderr, self.stderr_fd)
        os.close(self.saved_stdout)
        os.close(self.saved_stderr)
        self.outnull.close()
        self.errnull.close()
