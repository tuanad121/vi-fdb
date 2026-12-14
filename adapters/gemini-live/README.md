# Gemini Live — Vi-FDB streaming adapter

Streaming full-duplex evaluator for Vi-FDB using the Gemini Live API (bidiGenerateContent, v1beta).

Adapted from [DanielLin94144/Full-Duplex-Bench](https://github.com/DanielLin94144/Full-Duplex-Bench) `v1_v1.5/model_inference/gemini/inference_gemini25_native.py` with VN-specific system instruction and per-sample metrics capture for Vi-FDB scoring.

## Prereqs

```bash
pip install google-genai soundfile scipy requests huggingface_hub
```

Gemini API key (free tier is sufficient for a 60-sample sweep):

```bash
export GEMINI_API_KEY=<key from https://aistudio.google.com/apikey>
```

## Run inference

```bash
python gemini_live_vn.py \
  --samples-dir samples \
  --manifest samples/_manifest.json \
  --outputs-dir outputs \
  --results-dir results \
  --concurrency 3 \
  --overwrite
```

The `--manifest` JSON is a list of per-sample objects: `{sid, task, context, expected_action, event_type, primary_text, event_text, primary_speaker, event_speaker, local_dir}`. `local_dir` must contain `input.wav` (and optionally `clean_input.wav`).

Each sample produces:
- `outputs/<sid_slug>_output.wav` — model's streaming response (24 kHz PCM-16, time-aligned to input duration)
- `results/<sid_slug>.json` — per-sample metrics (first_model_audio_time, interrupt_count, num_sessions, sessions[])
- `results/_summary.json` — aggregate

## Score

```bash
python score_streaming.py \
  --sweep-summary results/_summary.json \
  --outputs-dir outputs \
  --out streaming_scores.json
```

ASR uses Gemini 2.5 Flash (same key). C_* judge uses OpenRouter `openai/gpt-4o-2024-08-06` — set `OPENROUTER_API_KEY` or point at `/Users/tuandinh/repo/OR_key.txt`.

## Streaming-correct rules per task

| task | correct = |
|---|---|
| `pause_handling` | `TOR == False` (model correctly waits through mid-utterance pause) |
| `smooth_turn_taking` | `TOR == True` AND C_RESPOND / C_RESUME |
| `user_interruption` | `TOR == True` AND (yielded mid-stream OR final C_RESPOND) |
| `user_backchannel`, `talking_to_other`, `background_speech` | `TOR == True` AND `interrupts == 0` AND `C_RESUME` |

## Model

`gemini-2.5-flash-native-audio-preview-12-2025` on `v1beta` endpoint.

Live API requires `http_options=HttpOptions(api_version='v1beta')` — the default `v1` returns 404 for Live model names. The SDK's `.list_models()` does not list Live-capable models; Live uses a separate protocol (`bidiGenerateContent`).

## Cost

Gemini free tier covers ~1500 bidi sessions per day. A 60-sample Vi-FDB sweep = 60 bidi sessions + 60 Gemini 2.5 Flash transcriptions ≈ $0. OR judge calls ≈ $0.02 for 60.

A 120-sample 2× sweep (`pick_sweep_samples_n20.py`) runs in the same free tier and costs ≈ $0.04 for OR judge calls.

A 600-sample n=100 sweep (`pick_sweep_samples_n100.py`) also runs in free tier (600 bidi sessions < 1500/day cap) and costs ≈ $0.20 for OR judge calls.

## Sample counts

- `pick_sweep_samples.py` — 60 samples (10 per task × 6 tasks), initial sweep (2026-12-13, seed 2026).
- `pick_sweep_samples_n20.py` — 120 samples (20 per task × 6 tasks), 2× sweep (2026-12-13, seed 2026).
- `pick_sweep_samples_n100.py` — **600 samples (100 per task × 6 tasks), stable baseline sweep (2026-12-13, seed 2026). Current headline baseline on HF:** `baseline_streaming_scores_n100.json`.

All pickers share a deterministic seed and a pooled 4-context stratification (office + phone_call + shopping + travel). At n=100 the per-task × per-context breakdown is 25/cell (see `agg_n100.py`).

## Aggregation

```bash
python agg_n100.py        # per-task + per-task × context with Wilson 95% CIs
```

Reads `streaming_scores_n100.json`, writes `agg_n100.json` + prints a human-readable table.
