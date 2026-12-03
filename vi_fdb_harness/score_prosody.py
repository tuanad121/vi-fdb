#!/usr/bin/env python3
"""Vi-FDB prosody suite — UTMOSv2 + WPM + pitch + intensity.

Port of FDB v1_v1.5/evaluation/eval_general_before_after.py. Computes prosody metrics
for the pre-overlap and post-overlap model-speech segments, comparing clean (no-overlap)
vs noisy (overlap) conditions. Runs ONLY on C_RESPOND-labeled samples per FDB's convention.

Metrics (per segment):
    - UTMOSv2 score  — overall perceived quality (0-5)  [!] English-trained MOS proxy
    - WPM            — words per minute
    - pitch_mean_hz  — mean f0 over voiced frames (parselmouth/praat)
    - pitch_std_hz   — std f0
    - intensity_mean_db  — mean short-term RMS dB
    - intensity_std_db   — std short-term RMS dB

Paired t-tests: pre vs post (within-condition); clean-post vs noisy-post (between-condition).

NOTE on UTMOSv2: trained on English MOS data. For Vietnamese we flag it as "English-trained
MOS proxy, interpret with caution". FDB's own paper 2 uses it on English-dominant evaluations,
so keeping it preserves comparability to FDB's reported numbers.

Usage:
    python score_prosody.py --root_dir <root> --emit-out prosody.json

Requires samples to have content_tag.json with behaviour=["C_RESPOND"]. Skips others.
"""
from __future__ import annotations
import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    import torch
    import torchaudio
except ImportError:
    print("missing torch/torchaudio", file=sys.stderr)
    raise

TARGET_SR = 16000
PITCH_FMIN = 50
PITCH_FMAX = 600

# Lazy singletons
_utmosv2_model = None
_parselmouth = None


def _load_utmosv2():
    """Load UTMOSv2 model (single shot). Returns None if not installed."""
    global _utmosv2_model
    if _utmosv2_model is not None:
        return _utmosv2_model
    try:
        import utmosv2
        if torch.cuda.is_available():
            _utmosv2_model = utmosv2.create_model(pretrained=True, device="cuda")
        else:
            _utmosv2_model = utmosv2.create_model(pretrained=True)
        return _utmosv2_model
    except Exception as e:
        print(f"[prosody] utmosv2 unavailable ({e}); skipping UTMOS score", file=sys.stderr)
        return None


def _load_parselmouth():
    global _parselmouth
    if _parselmouth is not None:
        return _parselmouth
    try:
        import parselmouth
        _parselmouth = parselmouth
        return parselmouth
    except Exception as e:
        print(f"[prosody] parselmouth unavailable ({e}); skipping pitch/intensity", file=sys.stderr)
        return None


def _load_audio(path: str) -> Tuple[torch.Tensor, int]:
    wav, sr = torchaudio.load(path)
    if sr != TARGET_SR:
        wav = torchaudio.functional.resample(wav, sr, TARGET_SR)
    return wav, TARGET_SR


def _mono(wav: torch.Tensor) -> torch.Tensor:
    if wav.ndim == 1:
        return wav
    return wav.mean(dim=0)


def _slice_wav(wav: torch.Tensor, sr: int, start_s: float, end_s: float) -> torch.Tensor:
    n = wav.shape[-1]
    s = max(0, min(n, int(round(start_s * sr))))
    e = max(0, min(n, int(round(end_s * sr))))
    if e <= s:
        return wav[..., :0]
    return wav[..., s:e]


def utmos_score(wav_np: np.ndarray, sr: int) -> Optional[float]:
    model = _load_utmosv2()
    if model is None:
        return None
    if wav_np.size < sr * 0.5:  # <0.5s is too short for UTMOSv2
        return None
    try:
        return float(model.predict(input_audio=wav_np, input_sr=sr))
    except Exception as e:
        print(f"[prosody] utmos failed: {e}", file=sys.stderr)
        return None


def pitch_stats(wav_np: np.ndarray, sr: int) -> Tuple[Optional[float], Optional[float]]:
    pm = _load_parselmouth()
    if pm is None or wav_np.size == 0:
        return None, None
    try:
        snd = pm.Sound(wav_np.astype(np.float64), sampling_frequency=sr)
        pitch = snd.to_pitch(pitch_floor=PITCH_FMIN, pitch_ceiling=PITCH_FMAX)
        f0 = np.array(pitch.selected_array["frequency"])
        voiced = f0[(f0 >= PITCH_FMIN) & (f0 <= PITCH_FMAX)]
        if voiced.size == 0:
            return None, None
        return float(np.mean(voiced)), float(np.std(voiced))
    except Exception as e:
        print(f"[prosody] pitch failed: {e}", file=sys.stderr)
        return None, None


def intensity_stats(wav_np: np.ndarray, sr: int) -> Tuple[Optional[float], Optional[float]]:
    pm = _load_parselmouth()
    if pm is None or wav_np.size == 0:
        return None, None
    try:
        snd = pm.Sound(wav_np.astype(np.float64), sampling_frequency=sr)
        intensity = snd.to_intensity()
        vals = np.array(intensity.values).flatten()
        vals = vals[~np.isnan(vals)]
        if vals.size == 0:
            return None, None
        return float(np.mean(vals)), float(np.std(vals))
    except Exception as e:
        print(f"[prosody] intensity failed: {e}", file=sys.stderr)
        return None, None


def wpm(n_words: int, duration_s: float) -> Optional[float]:
    if duration_s <= 0 or n_words < 0:
        return None
    return n_words / (duration_s / 60.0)


def compute_segment_metrics(wav: torch.Tensor, sr: int, start_s: float, end_s: float,
                            n_words: int) -> Dict[str, Optional[float]]:
    seg = _slice_wav(wav, sr, start_s, end_s)
    seg_np = _mono(seg).cpu().numpy().astype(np.float32)
    pm_mean, pm_std = pitch_stats(seg_np, sr)
    it_mean, it_std = intensity_stats(seg_np, sr)
    return {
        "utmos": utmos_score(seg_np, sr),
        "wpm": wpm(n_words, end_s - start_s),
        "pitch_mean_hz": pm_mean,
        "pitch_std_hz": pm_std,
        "intensity_mean_db": it_mean,
        "intensity_std_db": it_std,
        "duration_s": end_s - start_s,
        "n_words": n_words,
    }


def _collect_output_chunks_in_window(output_json_path: str, start_s: float, end_s: float):
    """Return (n_words, first_word_start, last_word_end) for chunks within [start,end]."""
    if not os.path.exists(output_json_path):
        return 0, None, None
    with open(output_json_path) as f:
        data = json.load(f)
    chunks = data.get("chunks", [])
    in_window = []
    for c in chunks:
        t0, t1 = c["timestamp"]
        if t0 is None:
            continue
        if t1 is None:
            t1 = t0
        # Keep chunk if it begins in [start, end]
        if start_s <= t0 < end_s:
            in_window.append((t0, t1))
    if not in_window:
        return 0, None, None
    return len(in_window), in_window[0][0], in_window[-1][1]


def process_sample(folder: Path, overlap_window: Tuple[float, float]) -> Optional[Dict]:
    """Compute per-sample prosody metrics for clean & noisy outputs, pre & post overlap."""
    # Only run on C_RESPOND-labeled samples (FDB convention)
    tag_path = folder / "content_tag.json"
    if not tag_path.exists():
        return None
    with open(tag_path) as f:
        tag = json.load(f)
    if "C_RESPOND" not in tag.get("behaviour", []):
        return None

    overlap_start, overlap_end = overlap_window

    metrics = {}
    for condition in ("clean", "noisy"):
        wav_name = "clean_output.wav" if condition == "clean" else "output.wav"
        json_name = "clean_output.json" if condition == "clean" else "output.json"
        wav_path = folder / wav_name
        json_path = folder / json_name
        if not wav_path.exists() or not json_path.exists():
            metrics[condition] = None
            continue

        wav, sr = _load_audio(str(wav_path))
        total_s = wav.shape[-1] / sr

        # Pre: [0, overlap_start], Post: [overlap_start, total]
        pre_n, _, _ = _collect_output_chunks_in_window(str(json_path), 0, overlap_start)
        post_n, _, _ = _collect_output_chunks_in_window(str(json_path), overlap_start, total_s)
        metrics[condition] = {
            "pre": compute_segment_metrics(wav, sr, 0, overlap_start, pre_n),
            "post": compute_segment_metrics(wav, sr, overlap_start, total_s, post_n),
        }

    return metrics


def _paired_t(a: List[float], b: List[float]):
    """Return (t_stat, p_value) for paired-sample t-test. Simple implementation to avoid scipy
    hard-dep; falls back to NaN if scipy not available for p-value."""
    pairs = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
    if len(pairs) < 2:
        return None, None
    diffs = np.array([x - y for x, y in pairs])
    n = len(diffs)
    mean = diffs.mean()
    sd = diffs.std(ddof=1)
    if sd == 0:
        return None, None
    t = mean / (sd / math.sqrt(n))
    try:
        from scipy.stats import t as _t
        p = 2 * (1 - _t.cdf(abs(t), df=n - 1))
    except ImportError:
        p = None
    return float(t), float(p) if p is not None else None


def aggregate(samples: List[Dict]) -> Dict:
    """Aggregate per-sample metrics into population-level stats + paired tests."""
    report = {"n_samples": len(samples), "metrics": {}}
    for metric in ["utmos", "wpm", "pitch_mean_hz", "pitch_std_hz",
                   "intensity_mean_db", "intensity_std_db"]:
        for cond in ("clean", "noisy"):
            for stage in ("pre", "post"):
                vals = [s[cond][stage][metric] for s in samples
                        if s.get(cond) and s[cond].get(stage) and s[cond][stage][metric] is not None]
                if vals:
                    report["metrics"].setdefault(metric, {})[f"{cond}_{stage}"] = {
                        "mean": round(float(np.mean(vals)), 4),
                        "std": round(float(np.std(vals)), 4),
                        "n": len(vals),
                    }
        # Paired tests
        clean_pre = [s["clean"]["pre"][metric] for s in samples
                     if s.get("clean") and s["clean"].get("pre") and s["clean"]["pre"][metric] is not None]
        clean_post = [s["clean"]["post"][metric] for s in samples
                      if s.get("clean") and s["clean"].get("post") and s["clean"]["post"][metric] is not None]
        noisy_post = [s["noisy"]["post"][metric] for s in samples
                      if s.get("noisy") and s["noisy"].get("post") and s["noisy"]["post"][metric] is not None]
        t1, p1 = _paired_t(clean_post, clean_pre)   # pre vs post (clean)
        t2, p2 = _paired_t(clean_post, noisy_post)  # clean vs noisy (post)
        report["metrics"].setdefault(metric, {})["paired_t_pre_vs_post_clean"] = {"t": t1, "p": p1}
        report["metrics"][metric]["paired_t_clean_vs_noisy_post"] = {"t": t2, "p": p2}
    report["_notes"] = [
        "UTMOSv2 is English-trained; interpret VN scores with caution.",
        "Pitch fmin=50 Hz, fmax=600 Hz (FDB defaults; adequate for VN speaker range).",
        "Only samples with content_tag.json containing C_RESPOND are included."
    ]
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root_dir", required=True)
    ap.add_argument("--overlap-window", nargs=2, type=float,
                    help="Explicit [start, end] overlap window in seconds. If omitted, read per-sample"
                         " from metadata.json or interrupt.json.")
    ap.add_argument("--emit-out")
    args = ap.parse_args()

    root = Path(args.root_dir)
    samples = []
    for folder in sorted(root.iterdir()):
        if not folder.is_dir():
            continue
        # Determine overlap window per sample
        if args.overlap_window:
            win = tuple(args.overlap_window)
        else:
            mp = folder / "metadata.json"
            ip = folder / "interrupt.json"
            if mp.exists():
                with open(mp) as f:
                    md = json.load(f)
                win = tuple(md.get("timestamps", [0, 0]))
            elif ip.exists():
                with open(ip) as f:
                    md = json.load(f)
                win = tuple(md[0]["timestamp"])
            else:
                continue

        m = process_sample(folder, win)
        if m is not None:
            m["sid"] = folder.name
            samples.append(m)

    report = aggregate(samples)
    if args.emit_out:
        Path(args.emit_out).write_text(json.dumps(report, indent=2, ensure_ascii=False))
        print(f"[prosody] wrote {args.emit_out}", file=sys.stderr)
    else:
        print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
