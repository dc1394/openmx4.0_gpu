#!/usr/bin/env python3
"""Fit local one-correction forecasts from separate, paired SCF diagnostics.

Train on independent runs only. Each record must come from the one-step
post-RR clone of the same H and X. Never infer its label from a two-step
trajectory. See docs/ADAPTIVE_SCF_V3.md for the input fields and limitations.
"""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import re
import statistics

SCHEMES = ('raw2', 'raw', 'centered2', 'centered')
MIN_COUNT = 100


def read_samples(log):
    seen = set()
    with log.open(errors='replace') as stream:
        for line in stream:
            if '<oa_trace> ' not in line:
                continue
            fields = {k: float(v) for k, v in re.findall(r'(\w+)=([^\s<]+)', line.split('<oa_trace> ')[1])}
            identity = tuple(fields[k] for k in ('step', 'owner', 'index'))
            if 'actual_s' not in fields or identity in seen:
                raise ValueError(f'{log} incomplete or duplicate OA record {identity}')
            seen.add(identity)
            yield fields
    if not seen:
        raise ValueError(f'{log} no checked solves')


def quantile(values):
    ordered = sorted(values)
    return ordered[min(len(ordered), math.ceil(.99 * (len(ordered) + 1))) - 1]


def fit(points, fixed):
    """Minimize 99th-percentile pinball loss in log space (0.01 slope mesh)."""
    xy = [(math.log(x), math.log(y)) for x, y in points]

    def loss(power):
        u = [y - power * x for x, y in xy]
        intercept = quantile(u)
        value = sum((.99 if v > intercept else -.01) * (v - intercept) for v in u)
        return value, power, intercept

    _, power, intercept = loss(2.) if fixed else min(loss(i / 100) for i in range(401))
    return math.exp(intercept), power


def strata(row):
    return tuple(int(row[k]) for k in ('n', 'm', 'products', 'path')) + (row['beta'], int(row['warm']))


def forecast(row, model):
    n, m, products, path, beta, count, centered, low, high, factor, power = model
    if count < MIN_COUNT or (n, m, products, path, beta) != strata(row)[:-1]:
        return math.inf
    x = row['centered' if centered else 'b0'] / row['a']
    if not 0 < x or not low <= x <= high:
        return math.inf
    return row['a'] * factor * x**power


def calibrate(rows):
    result = []
    groups = defaultdict(list)
    for row in rows:
        groups[strata(row)].append(row)
    for key, group in sorted(groups.items()):
        # Keep locally rejected j=2 outcomes. Omitting them would bias the
        # fit towards easy solves. Missing/failed clones disable a stratum.
        paired = [r for r in group if r['sampled'] == 1 and r['completed'] == 2 and
                  min(r['post1'], r['a']) > 0 and math.isfinite(r['post1'])]
        entry = dict(key=key, total=len(group), paired=len(paired), fits={})
        result.append(entry)
        if not paired:
            continue
        entry.update(rr=sum(r['sr'] > 0 for r in paired),
                     median_b1=statistics.median(r['post1'] for r in paired),
                     median_b2=statistics.median(r['post'] for r in paired),
                     actual_one_local=sum(4*r['post1'] <= r['tau'] for r in paired),
                     pre_vs_post=sum((4*r['pre1'] <= r['tau']) !=
                                     (4*r['post1'] <= r['tau']) for r in paired),
                     median_projection_s=statistics.median(r['projection_s'] for r in paired))
        for scheme in SCHEMES:
            centered = scheme.startswith('centered')
            x = [r['centered' if centered else 'b0']/r['a'] for r in paired]
            if any(not (v > 0 and math.isfinite(v)) for v in x):
                continue
            fit_data = list(zip(x, [r['post1']/r['a'] for r in paired]))
            factor, power = fit(fit_data, scheme.endswith('2'))
            model = [*key[:-1], len(paired), int(centered), min(x), max(x), factor, power]
            enabled = len(paired) == len(group) and len(paired) >= MIN_COUNT
            selected = [r for r in paired if enabled and 4*forecast(r, model) <= r['tau']]
            entry['fits'][scheme] = dict(model=model if enabled else None, factor=factor, power=power,
                                         selected=len(selected),
                                         missed=sum(4*r['post1'] > r['tau'] for r in selected))
    return result


def keywords(report, products, scheme, path):
    result = {}
    for entry in report:
        _, _, p, route, _, warm = entry['key']
        model = entry['fits'].get(scheme, {}).get('model')
        if p != products or route != path or not model:
            continue
        if warm in result:
            raise ValueError('calibrate one system and temperature per input')
        name = 'Warm' if warm else 'Cold'
        result[warm] = 'scf.Adaptive.' + name + 'Model ' + ' '.join(map(str, model)) + '\n'
    return ''.join(result.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('log', type=Path, nargs='+')
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if len(set(log.resolve() for log in args.log)) != len(args.log):
        parser.error('duplicate log')
    report = calibrate(row for path in args.log for row in read_samples(path))
    args.output.write_text(json.dumps(report, allow_nan=False, indent=2) + '\n')
    for entry in report:
        print(entry['key'], entry['paired'], '/', entry['total'], 'met local limit',
              entry.get('actual_one_local', 0), 'training selections',
              {k: v['selected'] for k, v in entry['fits'].items()})


if __name__ == '__main__':
    main()
