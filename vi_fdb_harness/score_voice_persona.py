#!/usr/bin/env python3
"""Voice-persona consistency scorer for Vi-FDB v1.1+.

Axis 3 of the 3-axis harness (#81). Voice-agnostic: measures whether the
model's output voice stays internally consistent across a benchmark run,
NOT whether it matches a specific reference voice. Comparable across
training rounds that pick different voices.

Metric: pairwise cosine over N ECAPA2 embeddings (one per model output
WAV). Emits mean, std, min, max, plus per-sample "drift" = 1 - cosine
to run centroid.

Usage:
    python score_voice_persona.py \
        --outputs-manifest outputs.jsonl \
        --wavs-dir /path/to/output/wavs \
        --emit-out run_persona.json

outputs.jsonl schema (one row per sample):
    {"sid": "v1_0/backchannel/000023", "output_wav": "backchannel_000023.wav"}

run_persona.json schema:
    {
      "n": 116,
      "aggregate": {"mean_pairwise": 0.84, "std": 0.07, "min": 0.42, "p5": 0.68, "p50": 0.85},
      "centroid_consistency": {"mean_cosine_to_centroid": 0.91, "min": 0.51},
      "outliers": [{"sid": ..., "cosine_to_centroid": 0.51}, ...],  # bottom 10% by cosine
      "per_sample": [{"sid": ..., "cosine_to_centroid": 0.91}, ...]
    }
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
from statistics import mean, pstdev

import numpy as np

try:
    import torch
    from speechbrain.inference.speaker import EncoderClassifier
    import soundfile as sf
    import torchaudio.functional as taf  # for resample; load via soundfile
except ImportError as e:
    print(f"[hint] install: uv pip install speechbrain soundfile 'torchaudio<2.11' 'torch<2.11'   (err: {e})", file=sys.stderr)
    raise


ECAPA_MODEL = "speechbrain/spkrec-ecapa-voxceleb"


class EcapaEncoder:
    """Thin wrapper around speechbrain ECAPA2 that returns 192-dim embeddings."""

    def __init__(self, device: str = "cuda"):
        self.device = device if torch.cuda.is_available() else "cpu"
        self.model = EncoderClassifier.from_hparams(
            source=ECAPA_MODEL,
            run_opts={"device": self.device},
            savedir="/tmp/_ecapa_cache",
        )

    def embed(self, wav_path: Path) -> np.ndarray:
        """Return L2-normalized 192-dim embedding.

        Uses soundfile for load (avoids torchaudio 2.11+ torchcodec requirement).
        """
        audio, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
        # soundfile returns (frames, channels); convert to (channels, frames)
        waveform = torch.from_numpy(audio.T)
        if sr != 16000:
            waveform = taf.resample(waveform, sr, 16000)
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        with torch.no_grad():
            emb = self.model.encode_batch(waveform.to(self.device)).squeeze().cpu().numpy()
        norm = np.linalg.norm(emb)
        return emb / norm if norm > 0 else emb


def pairwise_cosines(embs: np.ndarray) -> np.ndarray:
    """embs shape: (N, D), L2-normalized. Returns upper-triangle N*(N-1)/2 cosines."""
    sim = embs @ embs.T
    iu = np.triu_indices(len(embs), k=1)
    return sim[iu]


def score_persona(embs: np.ndarray, sids: list[str]) -> dict:
    """Compute aggregate + per-sample persona-consistency metrics.

    Returns a dict with:
    - n, aggregate (mean/std/min/p5/p50 of pairwise cosines)
    - centroid_consistency: cosine to run centroid for each sample (mean + min)
    - outliers: bottom 10% by centroid-cosine
    - per_sample: full per-sid centroid cosine
    """
    assert len(embs) == len(sids), f"emb/sid length mismatch: {len(embs)} vs {len(sids)}"
    n = len(embs)
    if n < 2:
        return {"n": n, "error": "need >= 2 samples for persona consistency"}

    pcos = pairwise_cosines(embs)
    centroid = embs.mean(axis=0)
    centroid /= np.linalg.norm(centroid)
    cc = embs @ centroid  # (N,) cosines to centroid

    per_sample = [{"sid": s, "cosine_to_centroid": float(c)} for s, c in zip(sids, cc)]
    per_sample.sort(key=lambda r: r["cosine_to_centroid"])
    k = max(1, int(np.ceil(n * 0.1)))
    outliers = per_sample[:k]

    return {
        "n": n,
        "aggregate": {
            "mean_pairwise": float(np.mean(pcos)),
            "std_pairwise": float(np.std(pcos)),
            "min_pairwise": float(np.min(pcos)),
            "p5_pairwise":  float(np.percentile(pcos, 5)),
            "p50_pairwise": float(np.percentile(pcos, 50)),
        },
        "centroid_consistency": {
            "mean_cosine_to_centroid": float(np.mean(cc)),
            "min_cosine_to_centroid":  float(np.min(cc)),
            "std_cosine_to_centroid":  float(np.std(cc)),
        },
        "outliers": outliers,
        "per_sample": per_sample,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outputs-manifest", required=True, type=Path,
                    help="JSONL with {sid, output_wav} per row")
    ap.add_argument("--wavs-dir", required=True, type=Path,
                    help="Base dir; output_wav is resolved against this")
    ap.add_argument("--emit-out", required=True, type=Path,
                    help="Where to write the persona-score JSON")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    args = ap.parse_args()

    rows = [json.loads(l) for l in args.outputs_manifest.read_text().splitlines() if l.strip()]
    print(f"[persona] loading ECAPA on {args.device} …", file=sys.stderr)
    enc = EcapaEncoder(device=args.device)

    sids, embs, failed = [], [], []
    for r in rows:
        wav = args.wavs_dir / r["output_wav"]
        if not wav.exists():
            failed.append({"sid": r["sid"], "reason": f"missing: {wav}"})
            continue
        try:
            e = enc.embed(wav)
            sids.append(r["sid"])
            embs.append(e)
        except Exception as ex:
            failed.append({"sid": r["sid"], "reason": str(ex)})
    embs = np.stack(embs) if embs else np.zeros((0, 192))

    result = score_persona(embs, sids)
    result["failed"] = failed
    result["ecapa_model"] = ECAPA_MODEL

    args.emit_out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    mp = result.get("aggregate", {}).get("mean_pairwise")
    mc = result.get("centroid_consistency", {}).get("min_cosine_to_centroid")
    print(f"[persona] n={result['n']}  "
          f"mean_pairwise={mp:.3f}" if isinstance(mp, (int, float)) else f"[persona] n={result['n']}  mean_pairwise=n/a",
          file=sys.stderr)
    if isinstance(mc, (int, float)):
        print(f"[persona] min_to_centroid={mc:.3f}  failed={len(failed)}", file=sys.stderr)
    else:
        print(f"[persona] failed={len(failed)}", file=sys.stderr)
    print(f"[persona] wrote {args.emit_out}", file=sys.stderr)


if __name__ == "__main__":
    main()
