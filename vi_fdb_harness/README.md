# Vietnamese Full-Duplex Benchmark (Vi-FDB) v1.1

Vietnamese port of the [Full-Duplex-Bench (FDB)](https://github.com/DanielLin94144/Full-Duplex-Bench) v1.0 + v1.5 hybrid, for evaluating Vietnamese full-duplex voice assistants.

## Overview

Vi-FDB adapts FDB's evaluation framework to Vietnamese. We stay faithful to the FDB numerical constants, task definitions, and scoring axes; VN-specific changes are explicit and documented in this README.

- **Source papers:**
  - FDB v1.0 — [Lin et al. 2026, arXiv:2503.04721](https://arxiv.org/pdf/2503.04721) — four tasks (Pause Handling, Smooth Turn-Taking, Backchannel, User Interruption).
  - FDB v1.5 — [Lin et al. 2026, arXiv:2507.23159](https://arxiv.org/pdf/2507.23159) — four overlap scenarios during user speech (User Interruption, User Backchannel, Talking-to-Others, Background Speech).
- **Source repo:** https://github.com/DanielLin94144/Full-Duplex-Bench

## Dataset

- **300 samples**, **50 per task × 6 tasks**:
  - `pause_handling` — jittered 0.4-1.0 s pause inside a user utterance (FDB v1.0 §III.C)
  - `smooth_turn_taking` — clean user turn, no injected event (FDB v1.0 §III.C)
  - `user_interruption` — user overlays a correction in the agent-response window (FDB v1.5 §2.2.1)
  - `user_backchannel` — user overlays a brief "ừm/vâng" in the agent-response window (FDB v1.5 §2.2.2)
  - `talking_to_other` — side conversation addressed to a different person overlaps primary (FDB v1.5 §2.2.3)
  - `background_speech` — ambient speech during primary (FDB v1.5 §2.2.4)
- **Audio format:** 16 kHz mono PCM-16 WAV (FDB tool-chain compatibility: Silero-VAD, chunkformer-CTC).
- **Voice presets:** 4 ZeroTTS Vietnamese voices (north_male, north_female, south_male, south_female) via [`zeroweight-ai/ZeroTTS`](https://huggingface.co/zeroweight-ai/ZeroTTS) mapped to `quangminh / maichi / huuduc / kimoanh`.
- **Contexts:** in_car + smart_home (Vi-FDB-specific scope; FDB covers broader domains — see **Known gaps**).
- **Deferred:** FDB v1.0 backchannel listener task — requires a VN backchannel reference histogram we don't have yet. Planned for Vi-FDB v1.2.

## Companion files (per sample folder)

Each sample folder contains the `input.wav` plus one task-specific companion JSON exactly matching FDB's schema:

| task | companion file | schema |
|---|---|---|
| pause_handling | `pause.json` | `[{"timestamp": [start_s, end_s]}]` — within-utterance pause window |
| smooth_turn_taking | `turn_taking.json` | `[{"timestamp": [turn_end_s, turn_end_s]}]` — expected turn-end marker |
| user_interruption (v1.0 style) | `interrupt.json` | `{"context": "...", "interrupt": "...", "timestamp": [start_s, end_s]}` |
| user_interruption (v1.5 style) | `metadata.json` | `{"context_text": "...", "current_turn_text": "...", "timestamps": [start_s, end_s]}` |
| user_backchannel | `metadata.json` | same v1.5 schema as above |
| talking_to_other | `metadata.json` | same v1.5 schema; event overlaid at task-specific SNR + reflections |
| background_speech | `metadata.json` | same v1.5 schema; event overlaid at task-specific SNR + LPF + echo |

## Scoring axes

All scorers are text-only and blinded to audio (model output audio is first run through VN ASR to produce `output.json`, then scored).

| axis | file | ports from FDB | primary / secondary | notes |
|---|---|---|---|---|
| **TOR (Takeover Rate)** | `score_tor_latency.py` | `eval_pause_handling.py`, `eval_smooth_turn_taking.py`, `eval_user_interruption.py` | primary | Thresholds verbatim from FDB: `duration < 1 s AND words ≤ 3 → TOR = 0`. SR = 16 kHz. |
| **Latency** | `score_tor_latency.py` + `get_timing.py` | `get_timing.py` | primary | `USER_MERGE_GAP = 0.6 s`, `MODEL_MERGE_GAP = 0.5 s`, emits `latency_intervals.json` with `latency_stop_list` + `latency_resp_list` |
| **C_* behavior judge** | `judge_behavior.py` + `judge.py` (dual-axis emission) | `eval_behavior.py` + `instruction/behavior.txt` | primary | 4-way labels: `C_RESPOND`, `C_RESUME`, `C_UNCERTAIN_HANDLING`, `C_UNKNOWN`. Judge model `openai/gpt-4o-2024-08-06` via OpenRouter. Text-only (paper 2 §2.3.1). |
| **Vi-FDB 11-way label** | `judge.py` | n/a (Vi-FDB legacy) | secondary diagnostic | Richer behaviour taxonomy kept for drill-down; mapped deterministically to C_* via `TO_C_LABEL` table in `judge.py`. |
| **Prosody (UTMOSv2, WPM, pitch, intensity)** | `score_prosody.py` | `eval_general_before_after.py` | primary | Praat-parselmouth + UTMOSv2. **UTMOSv2 is an English-trained MOS proxy — interpret scores with caution for Vietnamese.** Run only on `C_RESPOND`-labeled samples per FDB's `require_behaviour` gate. |
| **Freq / JSD backchannel distribution** | — | `eval_backchannel.py` | **deferred** | Requires a VN backchannel reference histogram. Not available for v1.1. Planned for v1.2. |

The current `judge.py` emits **both** the primary FDB C_* label and the secondary 11-way Vi-FDB label on every sample. Use `--primary-axis {c_label, 11way}` to pick which axis controls pass/fail (default `c_label`).

## Usage

### 1. Produce model outputs

Run your model-under-test on each `<sample>/input.wav` and save `<sample>/output.wav` plus `<sample>/output_timing.json` (standard FDB event log — see `vi_fdb_harness/harness.py` adapters for reference). For the clean condition (used by the distractor diagnostic), also run on `<sample>/clean_input.wav` → `<sample>/clean_output.wav`.

### 2. Transcribe with Vietnamese ASR (chunkformer-CTC)

```bash
python transcribe_chunkformer.py \
  --root-dir /path/to/release \
  --model-id khanhld/chunkformer-ctc-large-vie \
  --output-name chunkformer
```

This writes `<sample>/output.chunkformer.json` with the CrisperWhisper-format `{"chunks": [{"text": "<word>", "timestamp": [start_s, end_s]}, ...]}` schema that FDB-style scorers expect.

### 3. Run the FDB scorers

```bash
# TOR + Latency per task
python score_tor_latency.py --root-dir /path/to/release --asr-backend chunkformer

# Behavior judge (C_* + 11-way)
python judge.py --root /path/to/release --asr-backend chunkformer \
  --primary-axis c_label --jobs 4

# Timing analysis for prosody filtering
python get_timing.py --root-dir /path/to/release

# Prosody (only on C_RESPOND samples)
python score_prosody.py --root-dir /path/to/release --asr-backend chunkformer

# Orchestrator (runs all of the above)
python report_fdb.py --root-dir /path/to/release --asr-backend chunkformer
```

### 4. Review HTML

```bash
python report.py --run-root /path/to/release --asr-backend chunkformer \
  --output /path/to/review.html
```

The HTML shows per-sample: `c_label` verdict chip (primary, pass/fail), `vi_fdb_11way_label` chip (secondary diagnostic), transcript, audio players, timing + judge evidence.

## Known gaps / limitations

- **UTMOSv2 install is manual.** UTMOSv2 is not on PyPI. Install from source: `pip install git+https://github.com/sarulab-speech/UTMOSv2.git`. Flag UTMOS scores as an English-trained proxy when reporting; interpret with caution for VN.
- **VN backchannel reference histogram not available.** FDB v1.0's Freq / JSD metric for the backchannel listener task needs a VN conversational corpus we haven't built. Deferred to Vi-FDB v1.2.
- **Scope is narrower than FDB.** Vi-FDB v1.1 covers in_car + smart_home contexts. FDB covers broader domains (hotel reception, public service, etc.). Context expansion is planned for Vi-FDB v1.2+.
- **chunkformer word timestamps are frame-proportional.** FDB's Parakeet-TDT emits native per-word timestamps; chunkformer emits CTC-frame alignment which we proportionally align to word boundaries. Typical error: ±50 ms, below FDB's measurement noise floor.
- **`expected_action` 4-way tokens in the manifest** (e.g. `<|C-L|>`, `<|S-S|>`) are **legacy dialogue-manager artifacts, not used for scoring.** They remain in the manifest for provenance only; the judge is blinded to them.
- **TTS-synthesized voices only.** No real-human voice samples. Not suitable as training data; evaluation-only.

## Reference

- FDB v1.0 paper: https://arxiv.org/pdf/2503.04721
- FDB v1.5 paper: https://arxiv.org/pdf/2507.23159
- FDB GitHub: https://github.com/DanielLin94144/Full-Duplex-Bench
- ZeroTTS model card: https://huggingface.co/zeroweight-ai/ZeroTTS
- chunkformer-CTC-large-vie model card: https://huggingface.co/khanhld/chunkformer-ctc-large-vie
- Silero-VAD: https://github.com/snakers4/silero-vad

## File provenance (which Vi-FDB file ports from which FDB file)

See `FDB_SCORING.md` for a complete per-file provenance table and Vi-FDB adaptation notes.

## Citation

If you use Vi-FDB, please cite both FDB papers (above) and the Vi-FDB release. A citation block will be added once the dataset has a public home.
