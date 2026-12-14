# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

"""Inputs and result files shared by the installed EP backends."""
import hashlib
import json
from pathlib import Path
import torch


def make_inputs(args, rank):
    torch.manual_seed(args.seed + rank)
    n, h = args.max_tokens, args.hidden
    identity = torch.ones((n, h), dtype=torch.bfloat16, device='cuda') * (rank - 128)
    identity[:, -128:] = torch.arange(n, device='cuda').to(torch.bfloat16).view(-1, 1)
    perf = torch.randn((n, h), dtype=torch.bfloat16, device='cuda') * 0.1
    scores = torch.randn((n, args.num_experts), dtype=torch.float32, device='cuda').abs() + 1
    indices = torch.topk(scores, args.num_topk, dim=-1, sorted=True)[1]
    weights = torch.randn((n, args.num_topk), dtype=torch.float32, device='cuda').abs()
    return identity, perf, indices, weights


def expert_fixture(shape, rank, experts, indices, weights, seed=1):
    """Simulated GEMM output: a different vector per expert, invariant to row order.

    Dispatch arrival order may change. Constant rows within each expert let both
    backends reuse prepared expert output without timing GEMM/dequantization or
    silently pairing stale output rows with new source metadata.
    """
    gen = torch.Generator(device='cuda').manual_seed(50000 + seed)
    table = torch.randn((experts, shape[-1]), generator=gen,
                        dtype=torch.bfloat16, device='cuda') * 0.1
    epr = shape[0]
    packed = table[rank*epr:(rank+1)*epr, None, :].expand(shape).contiguous()
    reference = (table[indices.long()].float() * weights[..., None]).sum(1).to(torch.bfloat16)
    return packed, reference


def digest(tensor):
    return hashlib.sha256(tensor.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()


def save_result(result, output_dir):
    if not output_dir:
        raise ValueError('--output-dir is required')
    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)
    target = path / f"rank{result['rank']}_tokens{result['cur_tokens']}.json"
    target.write_text(json.dumps(result, indent=2) + '\n')
