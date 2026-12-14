#!/usr/bin/env python3
"""Aggregate n=100 streaming scores with Wilson 95% CIs + per-context breakdown.
Writes agg_n100.json (ingested by card-update script)."""
import json, math
from collections import defaultdict
from pathlib import Path

SCORES = Path(__file__).parent / 'streaming_scores_n100.json'
OUT = Path(__file__).parent / 'agg_n100.json'

TASKS = ['pause_handling', 'smooth_turn_taking', 'user_interruption',
         'user_backchannel', 'talking_to_other', 'background_speech']


def wilson(k, n, z=1.96):
    """Wilson 95% CI for binomial proportion (returns pct)."""
    if n == 0: return (None, None)
    p = k / n
    denom = 1 + z*z/n
    center = (p + z*z/(2*n)) / denom
    rad = (z / denom) * math.sqrt(p*(1-p)/n + z*z/(4*n*n))
    return (max(0.0, 100*(center - rad)), min(100.0, 100*(center + rad)))


def pct(k, n): return 100 * k / n if n else 0


def latencies(rows):
    xs = [r['latency_ms'] for r in rows if r.get('latency_ms') is not None and r.get('tor')]
    if not xs: return (None, None)
    xs.sort()
    p50 = xs[len(xs)//2]
    p90 = xs[int(len(xs) * 0.9)] if len(xs) >= 10 else xs[-1]
    return (p50, p90)


def main():
    rows = json.load(open(SCORES))
    by_task = defaultdict(list)
    by_task_ctx = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by_task[r['task']].append(r)
        by_task_ctx[r['task']][r['context']].append(r)

    agg = {'per_task': [], 'per_task_context': []}

    print(f'\n{"task":<22} n   TOR%   lat_p50  lat_p90  intr%   correct%   95% CI')
    print('-' * 90)
    for task in TASKS:
        xs = by_task.get(task, [])
        if not xs: continue
        n = len(xs)
        tor_k = sum(1 for r in xs if r.get('tor'))
        intr_k = sum(1 for r in xs if r.get('interrupts', 0) > 0)
        cor_k = sum(1 for r in xs if r.get('streaming_correct'))
        p50, p90 = latencies(xs)
        lo, hi = wilson(cor_k, n)
        agg['per_task'].append({
            'task': task, 'n': n,
            'tor_pct': pct(tor_k, n),
            'lat_p50_ms': p50, 'lat_p90_ms': p90,
            'intr_pct': pct(intr_k, n),
            'correct_pct': pct(cor_k, n),
            'correct_ci95_lo': lo, 'correct_ci95_hi': hi,
            'correct_ci95_width': (hi - lo) if (lo is not None and hi is not None) else None,
        })
        print(f'{task:<22} {n:<3} {pct(tor_k,n):>5.0f}% {str(p50):>7} {str(p90):>7} '
              f'{pct(intr_k,n):>5.0f}% {pct(cor_k,n):>7.0f}%   [{lo:5.1f}, {hi:5.1f}]')

    print(f'\n--- per-task x context (25/ctx typical) ---')
    print(f'{"task":<22} {"context":<12} n   TOR%  correct%   95% CI')
    print('-' * 80)
    for task in TASKS:
        for ctx in sorted(by_task_ctx[task].keys()):
            xs = by_task_ctx[task][ctx]
            n = len(xs)
            tor_k = sum(1 for r in xs if r.get('tor'))
            cor_k = sum(1 for r in xs if r.get('streaming_correct'))
            lo, hi = wilson(cor_k, n)
            agg['per_task_context'].append({
                'task': task, 'context': ctx, 'n': n,
                'tor_pct': pct(tor_k, n),
                'correct_pct': pct(cor_k, n),
                'correct_ci95_lo': lo, 'correct_ci95_hi': hi,
            })
            print(f'{task:<22} {ctx:<12} {n:<3} {pct(tor_k,n):>5.0f}% {pct(cor_k,n):>7.0f}%   '
                  f'[{lo:5.1f}, {hi:5.1f}]')

    OUT.write_text(json.dumps(agg, indent=2))
    print(f'\n[agg] wrote {OUT}')


if __name__ == '__main__':
    main()
