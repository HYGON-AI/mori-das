#!/usr/bin/env python3
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

"""Validate and report the DeepEP/MORI EP16 comparison."""
import argparse
import csv
import json
import math
from pathlib import Path


def collect(paths, backend):
    records = {}
    for root in map(Path, paths):
        exit_file = root / 'exit_code'
        if not exit_file.exists() or exit_file.read_text().strip() != '0':
            raise ValueError(f'run did not exit successfully: {root}')
        for path in root.glob('rank*_tokens*.json'):
            row = json.loads(path.read_text())
            key = (row['cur_tokens'], row['rank'])
            if key in records:
                raise ValueError(f'duplicate {backend} result: {key}')
            if row.get('backend') != backend or row.get('world') != 16 or not row.get('correctness'):
                raise ValueError(f'invalid result: {path}')
            records[key] = row
    tokens = {key[0] for key in records}
    expected = {(n, rank) for n in tokens for rank in range(16)}
    if not records or records.keys() != expected:
        raise ValueError(f'{backend}: incomplete rank coverage')
    return records


def write_csv(rows, filename):
    target = Path(filename)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    return target


def report_event_profile(deep, mori, filename):
    rows = []
    for tokens, rank in sorted(deep):
        row = {'tokens': tokens, 'rank': rank}
        for backend, records in (('deepep', deep), ('mori', mori)):
            metrics = records[tokens, rank].get('event_profile')
            if not metrics:
                raise ValueError(f'{backend} rank={rank} tokens={tokens}: expected Event + Kineto')
            for stage in ('event', 'dispatch', 'combine'):
                fields = ('avg_us', 'min_us', 'max_us', 'gbps') if stage == 'event' else ('avg_us', 'gbps')
                for field in fields:
                    value = metrics[stage][field]
                    if not math.isfinite(value) or value <= 0:
                        raise ValueError(f'{backend} rank={rank} tokens={tokens}: invalid {stage} {field}')
                    row[f'{backend}_{stage}_{field}'] = value
                if stage == 'event':
                    event = metrics[stage]
                    if not event['min_us'] <= event['avg_us'] <= event['max_us']:
                        raise ValueError(f'{backend} rank={rank} tokens={tokens}: inconsistent event timings')
        rows.append(row)
    target = write_csv(rows, filename)
    print(f'Validated: EP16, correctness, INT8 per-token, matching inputs/routes/weights. CSV: {target}')
    print('tokens | rank | D+C event (DeepEP / MORI us) | Dispatch (DeepEP / MORI us) | Combine (DeepEP / MORI us)')
    for row in rows:
        timing = ' | '.join(f'{row[f"deepep_{stage}_avg_us"]:.2f} / {row[f"mori_{stage}_avg_us"]:.2f}'
                            for stage in ('event', 'dispatch', 'combine'))
        print(f"{row['tokens']:6d} | {row['rank']:4d} | {timing}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--deepep', nargs='+', required=True)
    p.add_argument('--mori', nargs='+', required=True)
    p.add_argument('--timing', choices=('graph50', 'event-profile'), default='graph50')
    p.add_argument('--tokens', type=int, nargs='+', help='Expected token points')
    p.add_argument('--output', default='comparison.csv')
    args = p.parse_args()
    deep, mori = collect(args.deepep, 'deepep'), collect(args.mori, 'mori')
    if deep.keys() != mori.keys():
        raise ValueError('DeepEP and MORI cases differ')
    if args.tokens is not None and {tokens for tokens, _ in deep} != set(args.tokens):
        raise ValueError('observed token points differ from --tokens')

    config = ('max_tokens', 'hidden', 'experts', 'topk', 'seed', 'quant_type', 'quant_group_size')
    for key in deep:
        for name in config + ('routing_sha256', 'input_sha256', 'weights_sha256'):
            if deep[key][name] != mori[key][name]:
                raise ValueError(f'{key}: {name} mismatch')
        if mori[key]['implementation'] != 'InterNodeV1LLChunkedSync':
            raise ValueError('wrong MORI implementation')
        if (deep[key]['quant_type'], deep[key]['quant_group_size']) != (1, 0):
            raise ValueError(f'{key}: expected INT8 per-token')
    if args.timing == 'event-profile':
        report_event_profile(deep, mori, args.output)
        return

    for key in deep:
        for result in (deep[key], mori[key]):
            graph = result.get('graph50', {})
            if graph.get('pairs_per_graph') != 50 or graph.get('replays') != 3:
                raise ValueError(f'{key}: result is not Graph50 x 3')

    # all_reduce(MAX) makes these global samples identical on all ranks.
    for records in (deep, mori):
        for n in {key[0] for key in records}:
            expected_samples = records[n, 0]['graph50']['slowest_rank_samples_us']
            if any(records[n, rank]['graph50']['slowest_rank_samples_us'] != expected_samples
                   for rank in range(1, 16)):
                raise ValueError(f'tokens={n}: inconsistent global slowest-rank samples')

    rows = []
    for n in sorted({key[0] for key in deep}):
        d = deep[n, 0]['graph50']
        m = mori[n, 0]['graph50']
        row = {
            'tokens': n,
            'deepep_mean_us': d['slowest_rank_mean_us'],
            'deepep_std_us': d['slowest_rank_std_us'],
            'deepep_cv': d['slowest_rank_cv'],
            'mori_mean_us': m['slowest_rank_mean_us'],
            'mori_std_us': m['slowest_rank_std_us'],
            'mori_cv': m['slowest_rank_cv'],
            'mori_speedup': d['slowest_rank_mean_us'] / m['slowest_rank_mean_us'],
        }
        rows.append(row)

    target = write_csv(rows, args.output)

    print('Validated: EP16, correctness, INT8 per-token, matching inputs/routes/weights.')
    print('tokens | DeepEP mean +/- std (us) | MORI mean +/- std (us) | speedup')
    for row in rows:
        print(f"{row['tokens']:6d} | {row['deepep_mean_us']:8.2f} +/- {row['deepep_std_us']:6.2f} | "
              f"{row['mori_mean_us']:8.2f} +/- {row['mori_std_us']:6.2f} | {row['mori_speedup']:.3f}x")
    print(f'Protocol: 50 D+C pairs/graph, 3 replays, MAX(rank) per replay; CSV: {target}')


if __name__ == '__main__':
    main()
