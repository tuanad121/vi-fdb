#!/usr/bin/env python3
"""Vi-FDB Gemini Live streaming inference (VN).

Streams our 16kHz PCM-16 input.wav to Gemini Live at realtime pace, captures
model audio output into a time-aligned output.wav (same duration as input), and
records per-sample metrics for downstream scoring.

Model: gemini-2.5-flash-native-audio-preview-12-2025 (matches FDB-EN paper setup).
Adapted from DanielLin94144/Full-Duplex-Bench v1_v1.5/model_inference/gemini/
with VN-specific system instruction + explicit per-sample metrics JSON.
"""
from __future__ import annotations
import argparse, asyncio, json, math, os, time, traceback, wave
from pathlib import Path
from typing import List, Tuple

import numpy as np
import soundfile as sf
from scipy import signal as ss
from google import genai
from google.genai import types

SEND_SR = 16000
RECV_SR = 24000
CHUNK_SIZE = 1024
REC_TICK_MS = 10
MODEL = 'gemini-2.5-flash-native-audio-preview-12-2025'

SYSTEM_INSTRUCTION_VN = (
    "Bạn là trợ lý giọng nói tiếng Việt. Trả lời ngắn gọn, thân thiện, bằng tiếng Việt. "
    "You are a helpful Vietnamese voice assistant. Reply briefly and naturally in Vietnamese."
)

CONFIG = {
    'response_modalities': ['AUDIO'],
    'system_instruction': SYSTEM_INSTRUCTION_VN,
    'realtime_input_config': {
        'automatic_activity_detection': {
            'disabled': False,
            'start_of_speech_sensitivity': 'START_SENSITIVITY_HIGH',
            'end_of_speech_sensitivity': 'END_SENSITIVITY_HIGH',
            'prefix_padding_ms': 40,
            'silence_duration_ms': 300,
        },
        'activity_handling': 'START_OF_ACTIVITY_INTERRUPTS',
    },
}


class SyncRecorder:
    """Writes model audio to a wall-clock-aligned wav. Padded to input duration."""
    def __init__(self, sr: int, target_sec: float, outfile: str):
        self.sr = sr
        self.target_samples = int(round(target_sec * sr))
        self.queue: asyncio.Queue[bytes] = asyncio.Queue()
        self.outfile = outfile
        self.tick_samples = sr * REC_TICK_MS // 1000
        self._silence = np.zeros(self.tick_samples, dtype=np.int16)
        self.count = 0
        self.muted = False
        self.running = True
        self.audio_bytes_written = 0
        self.silence_samples_written = 0
        self.interrupt_count = 0
        # First model-audio tick (in seconds relative to session start)
        self.first_audio_time: float | None = None
        self._session_start: float | None = None

    def set_session_start(self, t: float):
        self._session_start = t

    async def add(self, pcm: bytes):
        if self.muted:
            self.muted = False
        if self.first_audio_time is None and self._session_start is not None:
            self.first_audio_time = time.time() - self._session_start
        await self.queue.put(pcm)

    def interrupt(self):
        cleared = 0
        while not self.queue.empty():
            try:
                self.queue.get_nowait(); cleared += 1
            except asyncio.QueueEmpty:
                break
        self.muted = True
        self.interrupt_count += 1

    def stop(self):
        self.running = False

    async def run(self):
        os.makedirs(os.path.dirname(self.outfile), exist_ok=True)
        wf = wave.open(self.outfile, 'wb')
        wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(self.sr)
        try:
            while self.running or self.count < self.target_samples:
                if not self.running and self.count >= self.target_samples:
                    break
                if not self.muted and not self.queue.empty():
                    pcm = await self.queue.get()
                    smp = np.frombuffer(pcm, dtype=np.int16)
                    if self.count + len(smp) <= self.target_samples:
                        wf.writeframes(pcm); self.count += len(smp); self.audio_bytes_written += len(pcm)
                    elif self.count < self.target_samples:
                        n = self.target_samples - self.count
                        wf.writeframes(smp[:n].tobytes()); self.audio_bytes_written += n * 2
                        self.count = self.target_samples
                else:
                    if self.count >= self.target_samples:
                        await asyncio.sleep(0.01); continue
                    remain = self.target_samples - self.count
                    n = min(self.tick_samples, remain)
                    smp = self._silence[:n]
                    wf.writeframes(smp.tobytes()); self.count += n; self.silence_samples_written += n
                if not self.muted and 'smp' in locals() and len(smp) > 0:
                    await asyncio.sleep(len(smp) / self.sr)
                elif self.muted and self.queue.empty():
                    await asyncio.sleep(self.tick_samples / self.sr)
            if self.count < self.target_samples:
                remaining = self.target_samples - self.count
                wf.writeframes(np.zeros(remaining, dtype=np.int16).tobytes())
                self.silence_samples_written += remaining
                self.count = self.target_samples
        finally:
            wf.close()


def resample_to_16k(input_path: Path) -> Tuple[Path, float]:
    data, sr = sf.read(input_path, always_2d=False)
    if data.ndim == 2:
        data = data.mean(axis=1)
    duration = len(data) / sr
    if sr != SEND_SR:
        g = math.gcd(int(sr), SEND_SR)
        data = ss.resample_poly(data, SEND_SR // g, int(sr) // g)
    data = np.clip(data * 32767, -32768, 32767).astype(np.int16) if data.dtype != np.int16 else data
    out_path = input_path.with_name(f'{input_path.stem}_16k.wav')
    sf.write(out_path, data, SEND_SR, subtype='PCM_16')
    return out_path, duration


def load_chunks(wav16k: Path) -> List[bytes]:
    data, _ = sf.read(wav16k, dtype='int16')
    pad = (-len(data)) % CHUNK_SIZE
    if pad:
        data = np.pad(data, (0, pad))
    return [data[i:i+CHUNK_SIZE].tobytes() for i in range(0, len(data), CHUNK_SIZE)]


async def run_session(client, session_id: int, chunks: List[bytes], start_idx: int,
                      rec: SyncRecorder, session_start: float, verbose=False) -> Tuple[int, dict]:
    chunk_duration = CHUNK_SIZE / SEND_SR
    session_done = False
    idx = start_idx
    total = len(chunks)
    was_interrupted_this_session = False
    audio_received_bytes = 0

    async with client.aio.live.connect(model=MODEL, config=CONFIG) as sess:
        async def sender():
            nonlocal idx, session_done
            while idx < total and not session_done:
                await sess.send_realtime_input(audio={'data': chunks[idx], 'mime_type': 'audio/pcm'})
                idx += 1
                await asyncio.sleep(chunk_duration)
            if not session_done:
                try:
                    await sess.send_realtime_input(audio_stream_end=True)
                except Exception:
                    pass

        async def receiver():
            nonlocal session_done, was_interrupted_this_session, audio_received_bytes
            async for resp in sess.receive():
                sc = resp.server_content
                if not sc:
                    continue
                if getattr(sc, 'interrupted', False):
                    rec.interrupt()
                    was_interrupted_this_session = True
                    session_done = True
                    return
                if sc.model_turn:
                    for part in sc.model_turn.parts:
                        if part.inline_data and isinstance(part.inline_data.data, bytes):
                            await rec.add(part.inline_data.data)
                            audio_received_bytes += len(part.inline_data.data)
                        if getattr(part, 'generation_complete', False):
                            session_done = True; return
                if getattr(sc, 'turn_complete', False) or getattr(sc, 'generation_complete', False):
                    session_done = True; return

        sender_task = asyncio.create_task(sender())
        receiver_task = asyncio.create_task(receiver())
        await sender_task
        try:
            await asyncio.wait_for(receiver_task, timeout=5.0)
        except asyncio.TimeoutError:
            receiver_task.cancel()

    return idx, {
        'session_id': session_id,
        'start_chunk': start_idx,
        'end_chunk': idx,
        'was_interrupted': was_interrupted_this_session,
        'audio_received_bytes': audio_received_bytes,
    }


async def process_one(input_wav: Path, output_wav: Path, metrics_path: Path,
                      overwrite=True, verbose=False) -> dict:
    if output_wav.exists() and not overwrite and metrics_path.exists():
        return json.loads(metrics_path.read_text())

    wav16k, duration = resample_to_16k(input_wav)
    chunks = load_chunks(wav16k)
    rec = SyncRecorder(RECV_SR, duration, str(output_wav))
    rec_task = asyncio.create_task(rec.run())

    client = genai.Client(
        api_key=os.environ['GEMINI_API_KEY'],
        http_options=types.HttpOptions(api_version='v1beta'),
    )

    session_start = time.time()
    rec.set_session_start(session_start)

    chunk_idx = 0
    session_id = 1
    sessions_log = []
    while chunk_idx < len(chunks):
        try:
            new_idx, slog = await run_session(client, session_id, chunks, chunk_idx, rec, session_start, verbose)
            sessions_log.append(slog)
        except Exception as e:
            sessions_log.append({'session_id': session_id, 'error': str(e)})
            break
        if new_idx == chunk_idx:
            chunk_idx += 1
        else:
            chunk_idx = new_idx
        session_id += 1

    rec.stop()
    await rec_task

    if wav16k.exists():
        wav16k.unlink()

    metrics = {
        'input_wav': str(input_wav),
        'output_wav': str(output_wav),
        'input_duration_sec': duration,
        'first_model_audio_time_sec': rec.first_audio_time,
        'audio_received_bytes': rec.audio_bytes_written,
        'audio_received_sec': rec.audio_bytes_written / 2 / RECV_SR,
        'silence_sec': rec.silence_samples_written / RECV_SR,
        'interrupt_count': rec.interrupt_count,
        'num_sessions': session_id - 1,
        'sessions': sessions_log,
        'model': MODEL,
    }
    metrics_path.write_text(json.dumps(metrics, indent=2))
    return metrics


async def main():
    p = argparse.ArgumentParser()
    p.add_argument('--samples-dir', required=True, help='Dir with per-sample subdirs (containing input.wav)')
    p.add_argument('--manifest', required=True, help='JSON list of sample metadata')
    p.add_argument('--outputs-dir', required=True)
    p.add_argument('--results-dir', required=True)
    p.add_argument('--overwrite', action='store_true')
    p.add_argument('--concurrency', type=int, default=1,
                   help='Parallel sessions. Live API free tier typically allows 3; start small.')
    args = p.parse_args()

    manifest = json.loads(Path(args.manifest).read_text())
    outputs_dir = Path(args.outputs_dir); outputs_dir.mkdir(parents=True, exist_ok=True)
    results_dir = Path(args.results_dir); results_dir.mkdir(parents=True, exist_ok=True)

    sem = asyncio.Semaphore(max(1, args.concurrency))
    all_results: list = [None] * len(manifest)

    async def work(i: int, m: dict):
        sid_slug = m['sid'].replace('/', '_')
        input_wav = Path(m['local_dir']) / 'input.wav'
        output_wav = outputs_dir / f'{sid_slug}_output.wav'
        metrics_path = results_dir / f'{sid_slug}.json'
        async with sem:
            t0 = time.time()
            try:
                metrics = await process_one(input_wav, output_wav, metrics_path, args.overwrite)
                metrics.update({'sid': m['sid'], 'task': m['task'], 'context': m['context'],
                                'expected_action': m['expected_action'],
                                'primary_text': m['primary_text'], 'event_text': m['event_text'],
                                'wall_clock_sec': round(time.time()-t0, 2)})
                fma = metrics.get('first_model_audio_time_sec')
                fma_str = f'first={fma:.1f}s' if fma else 'first=NONE'
                print(f'[{i+1}/{len(manifest)}] {m["task"]}/{m["context"]}  '
                      f'in={metrics["input_duration_sec"]:.1f}s  {fma_str}  '
                      f'out={metrics["audio_received_sec"]:.1f}s  intr={metrics["interrupt_count"]}  '
                      f'sess={metrics["num_sessions"]}  wall={metrics["wall_clock_sec"]}s')
                all_results[i] = metrics
            except Exception as e:
                print(f'[{i+1}/{len(manifest)}] FAIL {m["sid"]}: {e}')
                all_results[i] = {'sid': m['sid'], 'task': m['task'], 'context': m['context'], 'error': str(e)}

    await asyncio.gather(*[work(i, m) for i, m in enumerate(manifest)])

    summary_path = results_dir / '_summary.json'
    summary_path.write_text(json.dumps(all_results, ensure_ascii=False, indent=2))
    print(f'\n[summary] wrote {summary_path}')


if __name__ == '__main__':
    if not os.environ.get('GEMINI_API_KEY'):
        raise SystemExit('GEMINI_API_KEY not set')
    asyncio.run(main())
