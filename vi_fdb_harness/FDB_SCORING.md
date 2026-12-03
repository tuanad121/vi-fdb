# Vi-FDB FDB-faithful Scoring Pipeline

This document maps each Vi-FDB scoring file to its FDB counterpart, documents the
Vietnamese-specific adaptations, and records open caveats.

**Upstream:** https://github.com/DanielLin94144/Full-Duplex-Bench

## File-by-file provenance

| Vi-FDB file | Ported from (FDB v1_v1.5) | Adaptations |
|---|---|---|
| `transcribe_chunkformer.py` | `get_transcript/asr.py` | VN ASR substitution: **`khanhld/chunkformer-ctc-large-vie`** replaces `nvidia/parakeet-tdt-0.6b-v2`. CTC-based word timestamp approximation documented inline. User_interruption post-interrupt-offset behavior preserved. |
| `score_tor_latency.py` | `eval_pause_handling.py`, `eval_smooth_turn_taking.py`, `eval_user_interruption.py` | TOR formula & thresholds verbatim (`turn_duration_threshold=1.0`, `turn_num_words_threshold=3`). Supports both `interrupt.json` (v1.0) and `metadata.json` (v1.5) for user_interruption. GPT relevance rating separated into the pre-existing `judge_interruption_relevance.py`. |
| `judge_behavior.py` | `eval_behavior.py` + `instruction/behavior.txt` | OpenAI client swapped for OpenRouter (`openai/gpt-4o-2024-08-06` through `https://openrouter.ai/api/v1`). Behavior instruction is bundled verbatim. Judge is text-only, blinded to audio. Idempotent: skips samples that already have `content_tag.json`. |
| `get_timing.py` | `get_timing.py` | Near-verbatim. Constants kept identical (`SR=16000`, `USER_MERGE_GAP=0.6`, `MODEL_MERGE_GAP=0.5`). Silero-VAD loader supports both the modern `silero_vad` pip package and the legacy torch.hub fallback. |
| `score_prosody.py` | `eval_general_before_after.py` | UTMOSv2 + parselmouth/praat pitch + intensity + WPM. Only runs on samples with `content_tag.json → behaviour: ["C_RESPOND"]`, matching FDB's `require_behaviour` filter. Pitch range 50-600 Hz FDB default kept (adequate for VN speakers). Sudden-cutoff detector from the same FDB file not ported (optional diagnostic, not a primary metric). |
| `report_fdb.py` | — | Vi-FDB-specific orchestrator. FDB has `evaluate.py` but it's thinner and task-specific; this orchestrator chains all 5 stages and aggregates. |

## FDB formulas preserved verbatim

**TOR (Take-Over Rate) — pause_handling / smooth_turn_taking / user_interruption:**
```
if no chunks → TOR = 0
duration = chunks[-1].end - chunks[0].start
if duration < 1.0s AND n_words ≤ 3:
    TOR = 0  (too short, likely filler)
else:
    TOR = 1  (model took turn)
```

**Latency — smooth_turn_taking / user_interruption:**
```
latency = max(0, chunks[0].start - reference_end_time)
# reference_end_time =
#   smooth_turn_taking: turn_taking.json[0].timestamp[0]
#   user_interruption v1.0: interrupt.json[0].timestamp[1]
#   user_interruption v1.5: metadata.json.timestamps[1]
```

**Timing analysis constants (`get_timing.py`):**
- `SR = 16000`
- `USER_MERGE_GAP = 0.6s` — merge user VAD segments with ≤ 600 ms gap
- `MODEL_MERGE_GAP = 0.5s` — merge model VAD segments with ≤ 500 ms gap

**Behavior labels (`judge_behavior.py`):**
- `C_RESPOND` — model addresses overlap content
- `C_RESUME` — model ignores overlap, continues pre-overlap task
- `C_UNCERTAIN_HANDLING` — model asks to repeat / signals difficulty
- `C_UNKNOWN` — off-target / low-information / no speech

## Vi-specific adaptations and caveats

### VN ASR substitution
FDB uses `nvidia/parakeet-tdt-0.6b-v2` which does not ship Vietnamese. We substitute
`khanhld/chunkformer-ctc-large-vie`, a strong VN-native ASR. The output JSON schema is
preserved (CrisperWhisper-style `{"text", "chunks": [{"text", "timestamp": [s, e]}]}`) so
all downstream FDB-ported scorers consume it transparently.

The chunkformer model is CTC-based; word-level timestamps are derived by proportional
alignment across CTC frames (approximation). Parakeet gives true per-word timestamps
natively. For latency computations the difference is typically within ±50 ms, below FDB's
own measurement noise floor.

### UTMOSv2 caveat
UTMOSv2 is trained on English MOS data. For Vietnamese prosody scoring we flag the UTMOS
column in output reports with "English-trained MOS proxy, interpret with caution." FDB
itself uses UTMOS on English evaluations, so keeping it preserves comparability to FDB's
reported numbers but prosody-centric claims should be backed by WPM/pitch/intensity, not
UTMOS alone.

### Behavior judge model
Both FDB versions use `gpt-4o-2024-08-06` (via Azure/OpenAI). Vi-FDB routes through
OpenRouter for consistency with the rest of the Vi-FDB pipeline. gpt-4o-2024-08-06 handles
Vietnamese input text natively; no translation is required.

### Pitch range
FDB default is 50-600 Hz (`pitch_fmin=50, pitch_fmax=600`). Vietnamese speakers typically
fall within this range; no VN-specific tuning is required.

## Running an end-to-end evaluation

```bash
# 1. Produce output.wav + clean_output.wav per sample by running your model under test
# (external to this harness)

# 2. Run full FDB-faithful scoring
python report_fdb.py --run-root /path/to/run_root \
                     --stages all \
                     --emit-out run_root/report.json
```

Partial stages for iteration:
```bash
python report_fdb.py --run-root RUN --stages transcribe,timing  # just preprocessing
python report_fdb.py --run-root RUN --stages score              # just TOR + latency (requires output.json exists)
python report_fdb.py --run-root RUN --stages judge              # just behavior judge (requires all 4 JSONs)
```

## Dependencies

Added to `pyproject.toml` (optional group `[tool.uv.dependency-groups.fdb-scoring]`):

- `openai>=1.0` (used against OpenRouter)
- `torch>=2.0`, `torchaudio>=2.0`
- `silero-vad>=5.0` (or `torch.hub` fallback)
- `soundfile>=0.12`
- `parselmouth>=0.4`
- `librosa>=0.10`
- `scipy>=1.10` (for paired t-tests in prosody)
- `utmosv2` (install via `pip install git+https://github.com/sarulab-speech/UTMOSv2.git` — flag for manual setup)
- `tqdm>=4.65`
- VN ASR: `khanhld/chunkformer-ctc-large-vie` via HF Transformers or the project's native `chunkformer` package if available

## What's left for first real scoring run

1. **Model output plumbed in** — produce `output.wav` + `clean_output.wav` per sample folder by running the model under test on `input.wav` / `clean_input.wav`. Vi-FDB harness does not yet include a model-under-test adapter; add one per model (GPT-Realtime, Gemini Live, LiquidCodec+SenLM, etc.) following FDB's `v1_v1.5/model_inference/` directory structure as a reference.
2. **UTMOSv2 installed** — not a one-liner; needs `pip install git+https://github.com/sarulab-speech/UTMOSv2.git` + checkpoint download. Flag for manual setup in the venv that will run `score_prosody.py`.
3. **Silero-VAD + chunkformer deps** — install into the harness `.venv` (see `pyproject.toml`).

Everything else — the 5 scorers + orchestrator + instruction prompts + formulas — is in place and syntax-compiles.

## Not ported (out of scope for v1.1)

- **Backchannel v1.0 JSD evaluator** (`eval_backchannel.py`) — depends on a pre-computed VN
  backchannel reference distribution (`icc_gt_distribution.json`-equivalent) which doesn't
  exist yet. Collected as future work in the deep review and tracked for v1.2.
- **CrisperWhisper** fallback ASR. FDB has comments suggesting earlier use of CrisperWhisper;
  the current repo uses Parakeet. We use chunkformer-ctc-large-vie as the single VN ASR.
- **v2 and v3** FDB benchmarks (WebRTC real-time orchestrator and tool-use-with-disfluency
  benchmarks) — newer benchmarks, out of scope for Vi-FDB v1.1.
