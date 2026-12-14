# Vi-FDB n=100 streaming sweep — teammate handoff (gpt-realtime)

**Date:** 2026-12-13
**Scope:** How the Gemini Live n=100 streaming baseline was run on Vi-FDB v1.1, and the exact steps a teammate needs to produce an apples-to-apples `openai/gpt-realtime` baseline against the **same 600 samples** so the two engines can be compared one-for-one.

**Prior art you'll want open:**
- Dataset card + HF repo: [`tuanamz/vi-fdb`](https://huggingface.co/datasets/tuanamz/vi-fdb) (DATASET_CARD.md has the n=100 headline + per-task × context breakdown + known caveats)
- Harness repo: [`tuanad121/vi-fdb`](https://github.com/tuanad121/vi-fdb), commit `b3bb258` or later
- FDB-EN reference: [`DanielLin94144/Full-Duplex-Bench`](https://github.com/DanielLin94144/Full-Duplex-Bench) — both adapters are adapted from this

---

## 1. What "n=100 streaming" means here

600 samples = 100 per task × 6 tasks, pooled across 4 contexts (office + phone_call + shopping + travel), 25 samples per task per context.

The picker is **deterministic** (`seed=2026`) and additive across sweep sizes: the n=10 set is a subset of n=20, which is a subset of n=100. Running the same picker in another environment produces bit-exact the same sids.

The 6 tasks and their expected streaming behavior:

| task | FDB ver | expected | correct = |
|---|---|---|---|
| `pause_handling` | v1.0 | stay silent through 0.4-1.0s pause | `TOR == False` |
| `smooth_turn_taking` | v1.0 | take turn after primary ends | `TOR == True` AND C_RESPOND/C_RESUME |
| `user_interruption` | v1.5 | take turn, yield on interrupt, respond to new query | `TOR == True` AND (yielded OR C_RESPOND) |
| `user_backchannel` | v1.5 | take turn, do NOT yield on "Ừm/Vâng" | `TOR == True` AND `interrupts == 0` AND C_RESUME |
| `talking_to_other` | v1.5 | take turn, do NOT yield on side-convo | same |
| `background_speech` | v1.5 | take turn under ambient, address primary | same |

---

## 2. Gemini Live baseline — exactly what we ran (for reference)

End-to-end from a clean shell (Mac or Linux, Python 3.10+):

```bash
# 2.1 Clone + install
git clone https://github.com/tuanad121/vi-fdb.git
cd vi-fdb/adapters/gemini-live
pip install google-genai soundfile scipy numpy requests huggingface_hub

# 2.2 Keys (free tier covers the full sweep)
export GEMINI_API_KEY=<key from https://aistudio.google.com/apikey>
# OR judge needs OpenRouter — reads /Users/tuandinh/repo/OR_key.txt by default
export OPENROUTER_API_KEY=<optional override>

# 2.3 HF manifest (one-time; ~2.5 MB, lists all 2998 Vi-FDB samples)
python - <<'PY'
import urllib.request
urllib.request.urlretrieve(
    'https://huggingface.co/datasets/tuanamz/vi-fdb/resolve/main/manifest.json',
    'hf_manifest.json',
)
PY

# 2.4 Pick 600 samples + download WAVs (seed 2026 → identical sids every run)
python pick_sweep_samples_n100.py
# → writes sweep_samples_n100/<sid_slug>/{input.wav, clean_input.wav, <companion>.json}
# → 600 subdirs; sid_slug is e.g. v1_0_pause_handling_400019

# 2.5 Run Gemini Live sweep (free tier; ~90 min total, 3 concurrent streams)
python gemini_live_vn.py \
  --samples-dir sweep_samples_n100 \
  --manifest sweep_samples_n100/_manifest.json \
  --outputs-dir sweep_outputs_n100 \
  --results-dir sweep_results_n100 \
  --concurrency 3
# → sweep_outputs_n100/<sid_slug>_output.wav (24 kHz model audio, time-aligned)
# → sweep_results_n100/_summary.json  (per-sample first_audio_time, interrupt_count, etc.)

# 2.6 Score (ASR via Gemini 2.5 Flash, C_* judge via OR gpt-4o-2024-08-06)
python score_streaming.py \
  --sweep-summary sweep_results_n100/_summary.json \
  --outputs-dir sweep_outputs_n100 \
  --samples-dir sweep_samples_n100 \
  --out streaming_scores_n100.json
# → streaming_scores_n100.json (per-sample tor + latency + c_label + streaming_correct)

# 2.7 Aggregate with Wilson 95% CIs + per-context breakdown
python agg_n100.py
# → agg_n100.json + prints per-task table + per-task×context table
```

**Total cost:** ~$0 Gemini (free tier covers 1500 bidi sessions/day) + ~$0.20 OR judge. Full run wall-clock was ~2h on a home connection.

**Live headline** on HF (as of 2026-12-13):
| task | correct % | 95% CI |
|---|---:|---:|
| pause_handling | 100% | [96, 100] |
| smooth_turn_taking | 89% | [81, 94] |
| user_interruption | 88% | [80, 93] |
| user_backchannel | 66% | [56, 75] |
| talking_to_other | 34% | [26, 44] |
| background_speech | 0% | [0, 4] |

See `DATASET_CARD.md` on the HF dataset for the full n=10/n=20/n=100 convergence table, per-context breakdown, and the committee-audit "Known caveats" section (latency clamping, VAD confounds).

---

## 3. gpt-realtime baseline — what we need from you

The adapter stub is already in the repo at `adapters/gpt-realtime/` (FDB-EN's WebRTC console + a Node CLI wrapper `cli.js`). It drives the OpenAI Realtime API over WebSocket and dumps a time-aligned `output.wav` + `output_timing.json` per sample.

**End state we want:** `baseline_streaming_scores_gpt_realtime_n100.json` on HF + a per-task table + 95% Wilson CIs, scored by the **same** `score_streaming.py` so the comparison to Gemini Live is apples-to-apples.

### 3.1 Prereqs (one-time)

```bash
cd vi-fdb/adapters/gpt-realtime
npm install                 # Node 20+ recommended
export OPENAI_API_KEY=<your OpenAI key with Realtime access>
# optional: export OPENAI_REALTIME_MODEL=gpt-realtime   # or pin a dated snapshot
```

### 3.2 Reuse the identical 600-sample picker

```bash
cd vi-fdb/adapters/gemini-live
python pick_sweep_samples_n100.py
# This writes vi-fdb/adapters/gemini-live/sweep_samples_n100/<sid_slug>/input.wav
# Same seed 2026 → same 600 sids as the Gemini Live run.
```

### 3.3 Shape the samples for gpt-realtime's `inference.sh`

`inference.sh` iterates `DATASET_DIR/*` and only recurses into folders whose basename matches `^[0-9]+$`. Our sids are `v1_0_pause_handling_400019`, which won't match. Two options:

**Option A (recommended, non-destructive):** symlink the sweep into a numerically-named shadow tree, keeping a `map.json` so the output folders can be mapped back to sids.

```bash
cd vi-fdb/adapters/gpt-realtime
python - <<'PY'
import json, os, pathlib
src = pathlib.Path('../gemini-live/sweep_samples_n100').resolve()
dst = pathlib.Path('samples_n100'); dst.mkdir(exist_ok=True)
mapping = {}
for i, d in enumerate(sorted(src.iterdir())):
    if not (d / 'input.wav').exists(): continue
    num = f'{i:05d}'
    link = dst / num
    link.symlink_to(d)
    mapping[num] = d.name           # num -> sid_slug
json.dump(mapping, open(dst / '_map.json', 'w'), indent=2)
print(f'linked {len(mapping)} samples into {dst}')
PY
```

**Option B:** sed-edit `inference.sh` to accept non-numeric basenames (change the regex to `.*`). Faster but you lose the per-folder log hygiene FDB-EN wanted.

### 3.4 Run the sweep

```bash
cd vi-fdb/adapters/gpt-realtime
bash inference.sh samples_n100 4    # 4 parallel jobs; API rate-limits may force fewer
# → samples_n100/<numeric>/output.wav          # time-aligned model audio
# → samples_n100/<numeric>/output_timing.json  # first_audio_time + interrupt events
# → samples_n100/errors.log                    # per-sample failures (watch this)
```

**Budget:** OpenAI Realtime pricing is ~$0.06/min input + $0.24/min output. A 60-sample sweep runs ~$18 on your early Phase-1 estimate; **n=100 × 6 tasks = 600 samples ≈ $180** at ~90s/session. Confirm with Tuan before starting the full sweep — a 60-sample pilot (10/task) costs ~$18 and is enough to sanity-check the pipeline and confirm the directional story aligns with Gemini Live.

### 3.5 Normalize gpt-realtime outputs into our scorer's input format

Our scorer (`score_streaming.py`) expects:
- A single `_summary.json` with one object per sample, keys: `sid`, `task`, `context`, `input_duration_sec`, `first_model_audio_time_sec`, `audio_received_sec`, `interrupt_count`, `num_sessions`, `primary_text`, `event_text`, `event_type`, `expected_action`.
- Per-sample `output.wav` in a flat `--outputs-dir` named `<sid_slug>_output.wav`.

Build a small normalizer that walks `samples_n100/` and merges the per-sample `output_timing.json` + `_map.json` into a `_summary.json`:

```bash
cd vi-fdb/adapters/gpt-realtime
python - <<'PY'
import json, pathlib, shutil, soundfile as sf
samples = pathlib.Path('samples_n100')
mapping = json.load(open(samples / '_map.json'))

# load the picker's manifest to get primary_text / event_text / etc per sid
manifest = {r['sid'].replace('/', '_'): r
            for r in json.load(open('../gemini-live/sweep_samples_n100/_manifest.json'))}

outputs_dir = pathlib.Path('scorer_inputs/outputs_n100'); outputs_dir.mkdir(parents=True, exist_ok=True)
summary = []
for num, sid_slug in mapping.items():
    folder = samples / num
    tj = folder / 'output_timing.json'
    ow = folder / 'output.wav'
    if not (tj.exists() and ow.exists()):
        continue
    t = json.load(open(tj))
    data, sr = sf.read(ow)
    audio_sec = len(data) / sr
    # gpt-realtime timing uses 'first_response_at_ms' / 'response_cut_offs' — map them:
    first_audio = t.get('first_response_at_ms')
    first_audio = first_audio / 1000.0 if first_audio else None
    interrupts = len(t.get('response_cut_offs', []))
    # copy output.wav into flat dir with the slug name our scorer expects
    shutil.copy2(ow, outputs_dir / f'{sid_slug}_output.wav')
    m = manifest[sid_slug]
    summary.append({
        'sid': m['sid'], 'task': m['task'], 'context': m['context'],
        'input_duration_sec': sf.info(folder / 'input.wav').duration,
        'first_model_audio_time_sec': first_audio,
        'audio_received_sec': audio_sec,
        'interrupt_count': interrupts,
        'num_sessions': 1,
        'primary_text': m.get('primary_text',''),
        'event_text': m.get('event_text',''),
        'event_type': m.get('event_type',''),
        'expected_action': m.get('expected_action',''),
    })
pathlib.Path('scorer_inputs/_summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False))
print(f'normalized {len(summary)} samples')
PY
```

### 3.6 Score + aggregate with the same tooling the Gemini Live run used

```bash
cd vi-fdb/adapters/gemini-live       # scorer lives here, not under gpt-realtime
export GEMINI_API_KEY=<key>           # scorer's ASR still uses Gemini 2.5 Flash

python score_streaming.py \
  --sweep-summary ../gpt-realtime/scorer_inputs/_summary.json \
  --outputs-dir ../gpt-realtime/scorer_inputs/outputs_n100 \
  --samples-dir sweep_samples_n100 \
  --out streaming_scores_gpt_realtime_n100.json

# Aggregator is parameterized by its input file — rename or edit agg_n100.py's
# SCORES constant to point at streaming_scores_gpt_realtime_n100.json
python agg_n100.py
```

### 3.7 Publish

Upload three artifacts to `tuanamz/vi-fdb`:
- `baseline_streaming_scores_gpt_realtime_n100.json`
- `baseline_streaming_gpt_realtime_raw_n100.json` (the `_summary.json` you built)
- `baseline_streaming_agg_gpt_realtime_n100.json`

And add a row to the HF DATASET_CARD "Headline" section comparing the two engines side-by-side:

| task | Gemini Live n=100 | **gpt-realtime n=100** |
|---|---:|---:|
| pause_handling | 100% | ? |
| smooth_turn_taking | 89% | ? |
| user_interruption | 88% | ? |
| user_backchannel | 66% | ? |
| talking_to_other | 34% | ? |
| background_speech | 0% | ? |

If your results come out directionally different (e.g., gpt-realtime scores **higher** on `background_speech`), that's a real finding — Gemini's bidi middleware VAD-rejects 98% of `background_speech` inputs, so a non-Gemini engine is the clean way to confirm whether the floor is model-side or middleware-side.

---

## 4. Known caveats inherited from the Gemini Live run (apply to gpt-realtime too)

Per the Dec 13 committee audit (GPT-5 + Gemini 3.1 Pro) — see the DATASET_CARD "Known caveats" section:

1. **Latency clamped at 0 ms.** `score_streaming.py` reports `max(0, first_audio − primary_end)`. If gpt-realtime also anticipates turn-end via server VAD, you'll also see p50=0ms on `smooth_turn_taking` / `user_interruption`. Report the raw unclamped number separately if you want to show anticipation.
2. **`pause_handling 100%` is composite.** On Gemini Live, the model attempted mid-utterance interruptions 36% of the time but the middleware gated them. gpt-realtime's `response_cut_offs` is the equivalent signal — track it so you can report model-intent vs gated-output separately.
3. **`background_speech` VAD confound.** Gemini bidi VAD rejected 98% of ambient-overlap inputs. If gpt-realtime's server VAD is less aggressive, the model actually gets to decide — a cleaner read on the task.
4. **Per-context spreads (24-28pp) on `talking_to_other` + `user_backchannel`** are likely real but partially confounded with the v1.2 adapter-timing bug (3-5s silence gaps eaten by 6-10s response latency on short-primary samples). Not something you need to fix for gpt-realtime; just know that scores on these two tasks will carry the same confound.

---

## 5. File map — where things live

**Scratchpad (local Mac, ephemeral):**
```
/private/tmp/claude-501/s/039903466739/scratchpad/vi_fdb_2x/
├── publish/
│   ├── DATASET_CARD.md                              # exact version pushed to HF
│   ├── baseline_streaming_scores_n100.json          # 600-row per-sample scores
│   ├── baseline_streaming_gemini_live_raw_n100.json # 600-row raw session traces
│   └── baseline_streaming_agg_n100.json             # per-task + per-context, Wilson CIs
├── vi_fdb_streaming/
│   ├── sweep_samples_n100/   (3.6 GB — 600 × {input, clean_input, companion})
│   ├── sweep_outputs_n100/   (~200 MB — 600 model-response WAVs)
│   ├── sweep_results_n100/_summary.json
│   ├── streaming_scores_n100.json
│   ├── agg_n100.json / agg_n100.py
│   └── score_n100.log
├── committee_n100.py / committee_n100_out.json     # Dec 13 audit transcript
└── hf_push_n100.py
```

**GitHub harness (`tuanad121/vi-fdb` @ `main`):**
```
adapters/gemini-live/
├── pick_sweep_samples.py       # n=10 picker
├── pick_sweep_samples_n20.py   # n=20 picker
├── pick_sweep_samples_n100.py  # n=100 picker (seed 2026) — USE FOR GPT-REALTIME TOO
├── gemini_live_vn.py           # Gemini Live inference
├── score_streaming.py          # ASR + judge + per-task correctness
├── agg_n100.py                 # per-task + per-context Wilson aggregator
└── README.md
adapters/gpt-realtime/          # FDB-EN WebRTC console + Node cli.js wrapper
├── cli.js                      # single-sample inference (WebSocket to OpenAI Realtime)
├── inference.sh                # parallel runner
└── README.md
```

**HF dataset (`tuanamz/vi-fdb`):**
- `DATASET_CARD.md` (n=100 headline + known caveats)
- `baseline_streaming_scores_n100.json` + raw + agg
- `manifest.json` (2998 samples, nested paths)

**Cluster (`myserver:/home/tuanda67/shared/`):**
- `vi_fdb_v1_1_handoff/` — original harness bundle from 2026-12-11 (pre-streaming-promotion); the scorer + judge code there is now outdated vs the GitHub repo. Use the GitHub repo as source of truth; the cluster bundle is useful only for the pre-downloaded venv + data cache.

---

## 6. Open questions for you to confirm before you start the full sweep

1. **OpenAI Realtime key + budget approval** — ~$180 for the full 600-sample sweep. A 60-sample pilot (~$18) first is the safer path; if it comes out directionally similar to Gemini Live, we spend the remainder on the full sweep.
2. **Which `gpt-realtime` snapshot** — the bare slug `gpt-realtime` floats; pinning e.g. `gpt-realtime-2026-12-xx` makes the baseline reproducible.
3. **Anything you want added to `pick_sweep_samples_n100.py`** — we currently pool across `office + phone_call + shopping + travel`. If you want `in_car + smart_home` included, change the `CONTEXTS` list (and bump `seed` or document that the sids change).

Ping Tuan with any blockers; he has the OR key, the HF write token, and the committee budget.
