# Copyright (c) 2025 DeepSeek
# SPDX-License-Identifier: MIT
# Adapted from DeepEP tests/utils.py. See the repository's THIRD_PARTY_NOTICES.md.

"""Distributed and INT8 helpers for the MORI Graph50 comparison."""
import inspect
import os

import torch
import torch.distributed as dist


def init_dist(local_rank, local_size):
    world = int(os.environ.get('WORLD_SIZE', '1')) * local_size
    rank = int(os.environ.get('RANK', '0')) * local_size + local_rank
    params = {
        # MORI bootstrap exchanges CPU tensors; data collectives use CUDA.
        'backend': 'cpu:gloo,cuda:nccl',
        'init_method': f"tcp://{os.environ.get('MASTER_ADDR', '127.0.0.1')}:{os.environ.get('MASTER_PORT', '8361')}",
        'world_size': world,
        'rank': rank,
    }
    if 'device_id' in inspect.signature(dist.init_process_group).parameters:
        params['device_id'] = torch.device(f'cuda:{local_rank}')
    dist.init_process_group(**params)
    torch.set_default_dtype(torch.bfloat16)
    torch.set_default_device('cuda')
    torch.cuda.set_device(local_rank)
    return rank, world, dist.new_group(list(range(world)))


def calc_diff(x, y):
    x, y = x.double() + 1, y.double() + 1
    return (1 - 2 * (x * y).sum() / (x.square() + y.square()).sum()).item()


def per_token_cast_pc_back(x, scales):
    if x.numel() == 0:
        return x.to(torch.bfloat16)
    rows, hidden = x.shape
    aligned = (hidden + 127) // 128 * 128
    padded = torch.nn.functional.pad(x, (0, aligned - hidden)).float().view(rows, -1, 1)
    restored = padded * scales.view(rows, -1, 1).float()
    return restored.view(rows, aligned)[:, :hidden].to(torch.bfloat16).contiguous()
