#!/usr/bin/env python3
"""Vi-FDB ASR wrapper around khanhld/chunkformer-ctc-large-vie.

Ports FDB's v1_v1.5/get_transcript/asr.py (which uses nvidia/parakeet-tdt-0.6b-v2)
to a Vietnamese ASR model. Emits the exact FDB-expected JSON schema:

    {"text": "<full>", "chunks": [{"text": "<word>", "timestamp": [start_s, end_s]}, ...]}

Downstream FDB scorers consume output.json in this schema (CrisperWhisper-style).
We adopt the same shape for perfect compatibility with ported FDB code.

Usage:
    python transcribe_chunkformer.py --root_dir <per-sample folder root>
                                     [--audio_name output.wav]
                                     [--task user_interruption]  # offset after interrupt.json timestamp

For user_interruption tasks, FDB's `asr.py` offsets transcription by `interrupt.json[0].timestamp[1]`
(end of the interruption event), effectively transcribing only the post-interrupt model response.
This port preserves that behavior.

Model notes:
- khanhld/chunkformer-ctc-large-vie is a CTC-trained chunkformer; token-level timestamps are
  derived from CTC alignment. Word segmentation uses space-split on the decoded hypothesis and
  proportional time assignment per the alignment hops (approximation — FDB's parakeet gives
  per-word timestamps directly; CTC-based VN ASRs typically need this approximation).
- The HF repo ships the model + a short README. If chunkformer loader is unavailable, falls
  back to transformers AutoModelForCTC (works with CTC checkpoints).
"""
from __future__ import annotations
import argparse
import json
import os
import sys
import tempfile
from glob import glob
from pathlib import Path

try:
    import soundfile as sf
except ImportError:
    print("missing soundfile: pip install soundfile", file=sys.stderr)
    raise

MODEL_ID = "khanhld/chunkformer-ctc-large-vie"
TARGET_SR = 16000


def _load_asr():
    """Load chunkformer-ctc-large-vie. Returns a callable(wav_path) -> {text, chunks}."""
    try:
        # Preferred path: khanld/chunkformer package (pip install chunkformer).
        # API as of chunkformer 0.x: ChunkFormerModel.from_pretrained + endless_decode.
        from chunkformer import ChunkFormerModel
        import torch

        _device = "cuda" if torch.cuda.is_available() else "cpu"
        _model = ChunkFormerModel.from_pretrained(MODEL_ID).to(_device).eval()

        def _parse_ts(ts: str) -> float:
            # Chunkformer emits "HH:MM:SS:mmm"
            h, m, s, ms = ts.split(":")
            return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0

        def _run(wav_path):
            segs = _model.endless_decode(
                audio_path=str(wav_path),
                chunk_size=64,
                left_context_size=128,
                right_context_size=128,
                total_batch_duration=1800,
                return_timestamps=True,
            )
            # segs: list of {"decode": str, "start": "HH:MM:SS:mmm", "end": "..."}
            text_parts, chunks = [], []
            for seg in segs:
                seg_text = (seg.get("decode") or "").strip()
                if not seg_text:
                    continue
                text_parts.append(seg_text)
                s_t = _parse_ts(seg["start"])
                e_t = _parse_ts(seg["end"])
                words = seg_text.split()
                if not words:
                    continue
                per = (e_t - s_t) / len(words) if e_t > s_t else 0.0
                for i, w in enumerate(words):
                    chunks.append({
                        "text": w,
                        "timestamp": [s_t + i * per, s_t + (i + 1) * per],
                    })
            return {"text": " ".join(text_parts), "chunks": chunks}

        return _run
    except ImportError:
        pass

    # Fallback: transformers AutoModelForCTC + manual word-level alignment from token logits
    import numpy as np
    import torch
    from transformers import AutoProcessor, AutoModelForCTC

    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForCTC.from_pretrained(MODEL_ID)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device).eval()

    def _run(wav_path):
        wav, sr = sf.read(wav_path)
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if sr != TARGET_SR:
            import librosa
            wav = librosa.resample(wav.astype(np.float32), orig_sr=sr, target_sr=TARGET_SR)
            sr = TARGET_SR
        inputs = processor(wav, sampling_rate=sr, return_tensors="pt", padding=True)
        with torch.no_grad():
            logits = model(**{k: v.to(device) for k, v in inputs.items()}).logits
        pred_ids = torch.argmax(logits, dim=-1)[0].cpu().numpy()
        # Word-level timestamps from CTC alignment (approximate)
        chunks = _ctc_to_word_chunks(pred_ids, processor, logits.shape[1], sr, wav.shape[-1])
        text = " ".join(c["text"] for c in chunks)
        return {"text": text, "chunks": chunks}
    return _run


def _ctc_to_word_chunks(pred_ids, processor, n_frames: int, sr: int, n_samples: int):
    """Convert CTC frame-level predictions to word-level chunks with timestamps.

    Approximation: assume uniform time per frame (n_samples / n_frames). Merge consecutive
    non-blank tokens into words on word-boundary tokens (`|` or space).
    """
    seconds_per_frame = (n_samples / sr) / max(1, n_frames)
    blank_id = processor.tokenizer.pad_token_id if hasattr(processor.tokenizer, "pad_token_id") else 0
    # Collapse consecutive duplicates (CTC collapse)
    collapsed = []
    prev = -1
    for i, p in enumerate(pred_ids):
        if p != prev:
            collapsed.append((int(p), i))
            prev = int(p)
    # Decode token IDs to characters/pieces to assemble words
    vocab = processor.tokenizer.get_vocab()
    id_to_tok = {v: k for k, v in vocab.items()}
    chunks = []
    cur_word = ""
    cur_start = None
    cur_last = None
    for token_id, frame_idx in collapsed:
        if token_id == blank_id:
            continue
        tok = id_to_tok.get(token_id, "")
        if tok in ("|", " ", "▁") or tok.startswith(("|", "▁")):
            if cur_word:
                chunks.append({
                    "text": cur_word,
                    "timestamp": [cur_start * seconds_per_frame,
                                  (cur_last + 1) * seconds_per_frame]
                })
                cur_word = ""
                cur_start = None
            if tok.startswith(("|", "▁")) and len(tok) > 1:
                cur_word = tok.lstrip("|▁")
                cur_start = frame_idx
                cur_last = frame_idx
        else:
            if cur_start is None:
                cur_start = frame_idx
            cur_word += tok
            cur_last = frame_idx
    if cur_word:
        chunks.append({
            "text": cur_word,
            "timestamp": [cur_start * seconds_per_frame,
                          ((cur_last or cur_start) + 1) * seconds_per_frame]
        })
    return chunks


def transcribe_root(root_dir: str, task: str = None, audio_name: str = "output.wav"):
    """Transcribe every <folder>/<audio_name> under root_dir → <folder>/<audio_name_stem>.json."""
    audio_paths = sorted(glob(f"{root_dir}/*/{audio_name}"))
    if not audio_paths:
        print(f"no audio files under {root_dir}/*/{audio_name}", file=sys.stderr)
        return

    asr = _load_asr()
    json_stem = audio_name.rsplit(".", 1)[0]

    for audio_path in audio_paths:
        print(f"[chunkformer] {audio_path}")
        offset = 0.0
        work_path = audio_path

        # FDB user_interruption convention: transcribe only post-interrupt model speech
        if task == "user_interruption":
            meta_path = audio_path.replace(audio_name, "interrupt.json")
            if os.path.exists(meta_path):
                with open(meta_path) as f:
                    meta = json.load(f)
                _, end_interrupt = meta[0]["timestamp"]
                offset = float(end_interrupt)
                wav, sr = sf.read(audio_path)
                if wav.ndim > 1:
                    wav = wav.mean(axis=1)
                start_idx = int(offset * sr)
                wav = wav[start_idx:]
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                    sf.write(tmp.name, wav, sr)
                    work_path = tmp.name

        try:
            result = asr(work_path)
        finally:
            if work_path != audio_path and os.path.exists(work_path):
                os.unlink(work_path)

        # Shift word timestamps by offset
        if offset > 0:
            for c in result["chunks"]:
                c["timestamp"] = [c["timestamp"][0] + offset, c["timestamp"][1] + offset]

        out_path = audio_path.replace(audio_name, f"{json_stem}.json")
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        print(f"[chunkformer] wrote {out_path}  n_words={len(result['chunks'])}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root_dir", required=True)
    ap.add_argument("--task", default=None,
                    choices=[None, "pause_handling", "smooth_turn_taking",
                             "user_interruption", "user_backchannel",
                             "talking_to_other", "background_speech"])
    ap.add_argument("--audio_name", default="output.wav")
    args = ap.parse_args()
    transcribe_root(args.root_dir, task=args.task, audio_name=args.audio_name)
