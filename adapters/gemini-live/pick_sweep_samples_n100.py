#!/usr/bin/env python3
"""n=100 sweep: 100 samples per task × 6 tasks = 600, spread across 4 contexts.
Same stratification as n=10/n=20 pickers (deterministic seed 2026, pooled 4 contexts).
Writes to sweep_samples_n100/ to avoid clobbering n=20."""
import json, random, urllib.request
from pathlib import Path
from collections import defaultdict

HF_BASE = 'https://huggingface.co/datasets/tuanamz/vi-fdb/resolve/main/'
MANIFEST = Path(__file__).parent.parent / 'hf_manifest.json'
OUT = Path(__file__).parent / 'sweep_samples_n100'

TASKS = ['pause_handling', 'smooth_turn_taking', 'user_interruption',
         'user_backchannel', 'talking_to_other', 'background_speech']
CONTEXTS = ['office', 'phone_call', 'shopping', 'travel']
PER_TASK = 100  # 100 per task × 6 tasks = 600

def download(url: str, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists(): return
    urllib.request.urlretrieve(url, dst)

def main():
    m = json.load(open(MANIFEST))
    rng = random.Random(2026)
    by_task = defaultdict(list)
    for s in m['samples']:
        if s['context'] in CONTEXTS and s['task'] in TASKS:
            by_task[s['task']].append(s)
    picks = []
    for task in TASKS:
        by_ctx = defaultdict(list)
        for s in by_task[task]:
            by_ctx[s['context']].append(s)
        picked = []
        ctx_iter = sorted(by_ctx.keys())
        ctx_idx = 0
        exhausted = set()
        while len(picked) < PER_TASK and len(exhausted) < len(ctx_iter):
            ctx = ctx_iter[ctx_idx % len(ctx_iter)]
            if ctx not in exhausted and by_ctx[ctx]:
                choice = rng.choice(by_ctx[ctx])
                by_ctx[ctx].remove(choice)
                picked.append(choice)
                if not by_ctx[ctx]:
                    exhausted.add(ctx)
            ctx_idx += 1
        picks.extend(picked)
        print(f'  {task}: picked {len(picked)}')
    rows = []
    for i, s in enumerate(picks):
        local_dir = OUT / s['sid'].replace('/', '_')
        download(HF_BASE + s['wav_path'], local_dir / 'input.wav')
        if s.get('clean_wav_path'):
            download(HF_BASE + s['clean_wav_path'], local_dir / 'clean_input.wav')
        if s.get('companion_file'):
            download(HF_BASE + s['companion_file'], local_dir / Path(s['companion_file']).name)
        rows.append({'sid': s['sid'], 'context': s['context'], 'task': s['task'],
                     'expected_action': s['expected_action'], 'event_type': s['event_type'],
                     'primary_text': s['primary_text'], 'event_text': s['event_text'],
                     'primary_speaker': s['primary_speaker'], 'event_speaker': s['event_speaker'],
                     'local_dir': str(local_dir.resolve())})
        if (i+1) % 50 == 0: print(f'  downloaded {i+1}/{len(picks)}')
    (OUT / '_manifest.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2))
    print(f'[sweep-pick] wrote {len(rows)} samples to {OUT}')

if __name__ == '__main__':
    main()
