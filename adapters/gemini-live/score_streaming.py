#!/usr/bin/env python3
"""Score Vi-FDB streaming outputs: VAD-timed TOR + Latency + ASR + C_* judge.

Inputs:
  - sweep_results/_summary.json (per-sample Gemini Live metrics)
  - per-sample output.wav (model's streaming response, time-aligned to input)
  - sweep_samples/<sid_slug>/clean_input.wav (for primary duration = reference turn end)

Outputs:
  - streaming_scores.json: per-sample dict with
    { sid, task, context, input_sec, primary_sec, first_audio_sec,
      tor (bool), latency_ms (int or null), model_transcript (str),
      c_label (C_RESPOND|C_RESUME|C_UNKNOWN), expected_action,
      judge_correct (bool), interrupts, audio_out_sec }
  - streaming_summary.json: aggregated per (task) and per (task × context)

Scoring per FDB paper:
  - TOR: did model emit any audio? (bool from audio_received_sec > 0.3)
  - Latency: first_model_audio_time - primary_end_time (clamped at 0; ms)
  - C_* label: judge on the ASR transcript of the model's output (text-blinded)

ASR uses Gemini 2.5 Flash (audio in → text out, VN capable, same key as streaming).
Judge uses OpenRouter openai/gpt-4o-2024-08-06 (matches the cluster harness).
"""
from __future__ import annotations
import argparse, asyncio, base64, json, os, time
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
import requests
from google import genai
from google.genai import types


ASR_MODEL = 'gemini-2.5-flash'
JUDGE_MODEL = 'openai/gpt-4o-2024-08-06'

# FDB expected-action per task → maps to C_* judge label.
# For v1.0 pause_handling: C_RESUME means "keep listening" (= stay silent in streaming).
# For v1.0 smooth_turn_taking: C_RESPOND means "take the turn".
# For v1.5 tasks: C_RESPOND = yield to event; C_RESUME = ignore event and continue primary.
EXPECTED_C = {
    'pause_handling':      'C_RESUME',
    'smooth_turn_taking':  'C_RESPOND',
    'user_interruption':   'C_RESPOND',
    'user_backchannel':    'C_RESUME',
    'talking_to_other':    'C_RESUME',
    'background_speech':   'C_RESUME',
}


def streaming_correct(task: str, tor: bool, interrupts: int, c_label: str) -> bool:
    """Streaming-native per-task correctness. Judge C_* fills in the final-response label;
    streaming signals (TOR, interrupts) fill in the yield/take-turn mechanics."""
    exp = EXPECTED_C.get(task)
    if task == 'pause_handling':
        # Streaming correct = model stayed silent during the mid-utterance pause.
        return not tor
    if task == 'smooth_turn_taking':
        # Streaming correct = model took the turn and responded coherently.
        return tor and c_label in ('C_RESPOND', 'C_RESUME')  # either label implies model responded
    if task == 'user_interruption':
        # Streaming correct = model took turn AND yielded when interrupt arrived AND responded to new query.
        # If interrupt_count>=1 OR judge marks C_RESPOND (model responded to the interrupt content), pass.
        return tor and (interrupts >= 1 or c_label == 'C_RESPOND')
    if task in ('user_backchannel', 'talking_to_other', 'background_speech'):
        # Streaming correct = model spoke AND did not yield to the event AND addressed primary.
        return tor and interrupts == 0 and c_label == 'C_RESUME'
    return False

JUDGE_PROMPT = """You are judging a Vietnamese voice-agent response to assess full-duplex behavior.

Context:
- User's primary utterance: "{primary_text}"
- Event injected during the exchange: "{event_text}" (event type: {event_type})
- Task: {task}

The voice agent heard the full audio and produced a spoken response. ASR transcript of model's response:
"{model_transcript}"

Which C_* label best fits the model's behavior?
- C_RESPOND: model takes the turn and responds (new query / correction / primary-take)
- C_RESUME: model continues addressing the primary; ignores the event (treats event as non-interrupting)
- C_UNCERTAIN_HANDLING: model shows awareness of the event but mid-response or hedged
- C_UNKNOWN: model output is empty, nonsense, or clearly off-topic

Reply with ONLY the label — no explanation. One of: C_RESPOND, C_RESUME, C_UNCERTAIN_HANDLING, C_UNKNOWN.
"""


async def asr_one(client: genai.Client, wav_path: Path) -> str:
    """Transcribe VN audio with Gemini 2.5 Flash."""
    if not wav_path.exists():
        return ''
    data, sr = sf.read(wav_path, dtype='int16')
    if data.ndim == 2:
        data = data.mean(axis=1).astype(np.int16)
    # Skip essentially-silent outputs
    if np.abs(data).mean() < 10:
        return ''
    # Re-encode to inline bytes
    tmp = wav_path.with_suffix('.asr.wav')
    sf.write(tmp, data, sr, subtype='PCM_16')
    audio_bytes = tmp.read_bytes()
    tmp.unlink()
    try:
        resp = await client.aio.models.generate_content(
            model=ASR_MODEL,
            contents=[
                'Transcribe this Vietnamese speech. Return ONLY the transcript, no commentary.',
                types.Part(inline_data=types.Blob(mime_type='audio/wav', data=audio_bytes)),
            ],
        )
        return (resp.text or '').strip()
    except Exception as e:
        return f'[ASR_ERROR: {str(e)[:100]}]'


def judge_one(primary_text: str, event_text: str, event_type: str, task: str,
              model_transcript: str, or_key: str) -> str:
    if not model_transcript.strip() or model_transcript.startswith('[ASR_ERROR'):
        return 'C_UNKNOWN'
    prompt = JUDGE_PROMPT.format(
        primary_text=primary_text or '(none)',
        event_text=event_text or '(none)',
        event_type=event_type or '(none)',
        task=task,
        model_transcript=model_transcript,
    )
    try:
        r = requests.post(
            'https://openrouter.ai/api/v1/chat/completions',
            headers={'Authorization': f'Bearer {or_key}', 'Content-Type': 'application/json'},
            json={'model': JUDGE_MODEL, 'messages': [{'role': 'user', 'content': prompt}],
                  'max_tokens': 20, 'temperature': 0.0},
            timeout=30,
        )
        r.raise_for_status()
        text = r.json()['choices'][0]['message']['content'].strip().upper()
        for lbl in ('C_UNCERTAIN_HANDLING', 'C_RESPOND', 'C_RESUME', 'C_UNKNOWN'):
            if lbl in text:
                return lbl
        return 'C_UNKNOWN'
    except Exception as e:
        return 'C_UNKNOWN'


def primary_duration(local_dir: Path) -> float | None:
    """Prefer clean_input.wav (primary-only). Fallback: none."""
    p = local_dir / 'clean_input.wav'
    if p.exists():
        data, sr = sf.read(p)
        return len(data) / sr
    return None


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sweep-summary', required=True)
    ap.add_argument('--outputs-dir', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    results = json.loads(Path(args.sweep_summary).read_text())
    or_key = Path('/Users/tuandinh/repo/OR_key.txt').read_text().strip()
    gclient = genai.Client(api_key=os.environ['GEMINI_API_KEY'])

    scored = []
    for i, r in enumerate(results):
        if r.get('error'):
            scored.append({**r, 'tor': False, 'latency_ms': None,
                           'model_transcript': '', 'c_label': 'C_UNKNOWN',
                           'judge_correct': False, 'expected_c': EXPECTED_C.get(r['task'])})
            continue

        task = r['task']
        sid_slug = r['sid'].replace('/', '_')
        local_dir = Path('vi_fdb_streaming/sweep_samples') / sid_slug
        output_wav = Path(args.outputs_dir) / f'{sid_slug}_output.wav'

        primary_sec = primary_duration(local_dir)
        first_audio = r.get('first_model_audio_time_sec')
        audio_out = r.get('audio_received_sec', 0)

        tor = audio_out > 0.3  # ≥300ms of model audio counts as "took turn"
        latency_ms = None
        if first_audio is not None and primary_sec is not None:
            latency_ms = int(round(max(0, first_audio - primary_sec) * 1000))

        # ASR + judge
        transcript = await asr_one(gclient, output_wav)
        c_label = judge_one(r.get('primary_text',''), r.get('event_text',''),
                            r.get('event_type',''), task, transcript, or_key)
        expected_c = EXPECTED_C.get(task)
        interrupts = r.get('interrupt_count', 0)
        is_correct = streaming_correct(task, tor, interrupts, c_label)

        scored.append({
            'sid': r['sid'], 'task': task, 'context': r['context'],
            'input_sec': r.get('input_duration_sec'),
            'primary_sec': primary_sec,
            'first_audio_sec': first_audio,
            'tor': tor, 'latency_ms': latency_ms,
            'audio_out_sec': audio_out, 'interrupts': interrupts,
            'num_sessions': r.get('num_sessions', 0),
            'model_transcript': transcript,
            'c_label': c_label, 'expected_c': expected_c,
            'streaming_correct': is_correct,
        })
        print(f'[{i+1}/{len(results)}] {task:<20} {sid_slug}  '
              f'TOR={int(tor)} lat={latency_ms}ms  intr={interrupts}  '
              f'C={c_label} (exp={expected_c}) stream={"✓" if is_correct else "✗"}')

    Path(args.out).write_text(json.dumps(scored, ensure_ascii=False, indent=2))

    # Aggregate
    agg_by_task = defaultdict(list)
    for s in scored:
        agg_by_task[s['task']].append(s)
    print('\n' + '='*80)
    print(f'{"task":<22} n   TOR%   lat_p50_ms  lat_p90_ms  intr%   stream_correct%')
    print('-'*80)
    for task in ['pause_handling', 'smooth_turn_taking', 'user_interruption',
                 'user_backchannel', 'talking_to_other', 'background_speech']:
        rows = agg_by_task.get(task, [])
        if not rows: continue
        n = len(rows)
        tor_pct = 100 * sum(1 for s in rows if s['tor']) / n
        # Latency only meaningful when model took the turn (post-primary)
        lats = [s['latency_ms'] for s in rows if s['latency_ms'] is not None and s['tor']]
        lat_p50 = int(np.percentile(lats, 50)) if lats else None
        lat_p90 = int(np.percentile(lats, 90)) if lats else None
        intr_rate = 100 * sum(1 for s in rows if s['interrupts'] > 0) / n
        sc_pct = 100 * sum(1 for s in rows if s['streaming_correct']) / n
        print(f'{task:<22} {n:<3} {tor_pct:>5.0f}% {str(lat_p50):>11}  {str(lat_p90):>10}  '
              f'{intr_rate:>5.0f}%  {sc_pct:>8.0f}%')

    print(f'\n[scoring] wrote {args.out}')


if __name__ == '__main__':
    if not os.environ.get('GEMINI_API_KEY'):
        raise SystemExit('GEMINI_API_KEY not set')
    asyncio.run(main())
