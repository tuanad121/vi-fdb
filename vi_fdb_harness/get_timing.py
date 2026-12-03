#!/usr/bin/env python3
"""Vi-FDB get_timing — silero_vad-based latency interval analysis.

Direct port of FDB v1_v1.5/evaluation/get_timing.py. Writes `latency_intervals.json`
per sample folder with:

    {"latency_stop_list": [[overlap_start_s, overlap_end_s], ...],
     "latency_resp_list": [[response_start_s, response_end_s], ...]}

Constants kept FDB-identical:
    SR = 16000
    USER_MERGE_GAP = 0.6  (merge user pauses <= 600 ms)
    MODEL_MERGE_GAP = 0.5 (merge model splits <= 500 ms)
"""
from __future__ import annotations
import argparse
import importlib
import json
from pathlib import Path
from typing import List, Tuple

import torch
import torchaudio

SR = 16_000
USER_MERGE_GAP = 0.6
MODEL_MERGE_GAP = 0.5
AUDIO_EXT = "wav"
OUT_FILENAME = "latency_intervals.json"


def _load_silero():
    """Load silero_vad via its Python package or torch.hub. Returns `_vad_ts(wav)` callable."""
    vad_module = importlib.import_module("silero_vad")
    if hasattr(vad_module, "VoiceActivityDetector"):
        from silero_vad import VoiceActivityDetector
        _VAD = VoiceActivityDetector(sample_rate=SR)

        def _vad_ts(w):
            return [(t["start"], t["end"]) for t in _VAD.get_speech_ts(w)]
        return _vad_ts

    from silero_vad import get_speech_timestamps
    _M, _ = torch.hub.load("snakers4/silero-vad", model="silero_vad",
                            trust_repo=True, onnx=False)

    def _vad_ts(w):
        return [(t["start"], t["end"])
                for t in get_speech_timestamps(w, _M, sampling_rate=SR)]
    return _vad_ts


def load_wav(p: Path) -> torch.Tensor:
    wav, sr = torchaudio.load(str(p))
    if sr != SR:
        wav = torchaudio.functional.resample(wav, sr, SR)
    return wav.squeeze(0)


def _merge(seg: List[Tuple[float, float]], gap_thr: float) -> List[Tuple[float, float]]:
    if not seg:
        return []
    seg = sorted(seg)
    merged = [seg[0]]
    for s, e in seg[1:]:
        ps, pe = merged[-1]
        if s - pe <= gap_thr:
            merged[-1] = (ps, max(pe, e))
        else:
            merged.append((s, e))
    return merged


def seg_sec(wav, vad_ts_fn, gap_thr):
    return _merge([(s / SR, e / SR) for s, e in vad_ts_fn(wav)], gap_thr)


def overlaps(user: List[Tuple[float, float]],
             model: List[Tuple[float, float]]) -> List[List[float]]:
    raw = []
    i = j = 0
    while i < len(user) and j < len(model):
        u_s, u_e = user[i]
        m_s, m_e = model[j]
        s = max(u_s, m_s)
        e = min(u_e, m_e)
        if e > s:
            raw.append((s, e))
        if u_e < m_e:
            i += 1
        else:
            j += 1
    best = {}
    for s, e in raw:
        key = int(round(e * 1000))
        if key not in best or (e - s) < (best[key][1] - best[key][0]):
            best[key] = (s, e)
    return [[round(s, 3), round(e, 3)]
            for s, e in sorted(best.values(), key=lambda x: x[1])]


def response_gaps(user: List[Tuple[float, float]],
                  model: List[Tuple[float, float]]) -> List[List[float]]:
    model_starts = [s for s, _ in model]
    tmp = {}
    for u_s, u_e in user:
        nxt = next((s for s in model_starts if s > u_e), None)
        if nxt is None:
            continue
        key = int(round(nxt * 1000))
        candidate = [round(u_e, 3), round(nxt, 3)]
        if key not in tmp or candidate[0] > tmp[key][0]:
            tmp[key] = candidate
    return [iv for _, iv in sorted(tmp.items(), key=lambda kv: kv[1][1])]


def process_folder(fld: Path, vad_ts_fn) -> dict:
    user_seg = seg_sec(load_wav(fld / f"input.{AUDIO_EXT}"), vad_ts_fn, USER_MERGE_GAP)
    model_seg = seg_sec(load_wav(fld / f"output.{AUDIO_EXT}"), vad_ts_fn, MODEL_MERGE_GAP)
    data = {
        "latency_stop_list": overlaps(user_seg, model_seg),
        "latency_resp_list": response_gaps(user_seg, model_seg),
    }
    with open(fld / OUT_FILENAME, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"[timing] {fld.name} → {OUT_FILENAME}")
    return data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root_dir", required=True)
    args = ap.parse_args()

    vad_ts_fn = _load_silero()
    root_dir = Path(args.root_dir)
    for fld in sorted(root_dir.iterdir()):
        if (fld / f"input.{AUDIO_EXT}").exists() and (fld / f"output.{AUDIO_EXT}").exists():
            process_folder(fld, vad_ts_fn)


if __name__ == "__main__":
    main()
