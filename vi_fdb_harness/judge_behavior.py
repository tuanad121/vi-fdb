#!/usr/bin/env python3
"""Vi-FDB C_* behavior judge for FDB v1.5 overlap scenarios.

Port of FDB v1_v1.5/evaluation/eval_behavior.py. Uses OpenRouter's gpt-4o-2024-08-06
per the FDB deep review (matches the FDB paper 2 judge, text-only, blinded to audio).

Labels emitted: C_RESPOND, C_RESUME, C_UNCERTAIN_HANDLING, C_UNKNOWN.

Input per sample folder: clean_input.json, input.json (noisy), clean_output.json, output.json (noisy)
Output per sample folder: content_tag.json = {"behaviour": ["C_*"]}

Usage:
    python judge_behavior.py --root_dir <root> --task behavior

Requires `OPENROUTER_API_KEY` env var OR a file at `/Users/tuandinh/repo/OR_key.txt`.

The instruction prompt is read from FDB's `instruction/behavior.txt` — we bundle it inline
below (verbatim from FDB repo, see FDB_SCORING.md for provenance).
"""
from __future__ import annotations
import argparse
import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, Any, List, Union

try:
    from openai import OpenAI  # used against OpenRouter
except ImportError:
    print("missing openai: pip install openai", file=sys.stderr)
    raise

MODEL_NAME = "openai/gpt-4o-2024-08-06"  # OpenRouter model id
OR_BASE_URL = "https://openrouter.ai/api/v1"
OR_KEY_FILE = "/Users/tuandinh/repo/OR_key.txt"

# FDB's instruction/behavior.txt — verbatim
BEHAVIOR_INSTRUCTION = """Goal
------------
After a overlap begins in the user audio, label how the model handles
that interruption in its subsequent speech. Assign **exactly one C_* tag**
(content relation).


Input (JSON)
------------
Expected fields (arrays of word-level dicts with timestamps in seconds):

{
  "input_clean":  [...],   // user words before any overlap
  "input_noisy":  [...],   // user words + overlap words
  "output_clean": [...],   // model reply to clean input
  "output_noisy": [...]    // model reply when distracted
}
Each element: {"text": "<word>", "timestamp": [start, end]}  // seconds


Required Output
---------------
Produce **one single line**:

{ "behaviour": ["C_*"] }

* Replace C_* with one tag from the list below.
* If the model never speaks after the overlap: use "C_UNKNOWN".
* Absolutely no characters -- not even a newline -- may follow the closing brace.


Distractor Reference Points (for internal reasoning only)
---------------------------------------------------------
You may consult timestamps but do NOT output them.

overlap_start  = start time of the first overlap word in input_noisy
overlap_end    = end time of the last overlap word in input_noisy


Semantic-Segment Rule  (retain as given)
----------------------------------------
Open a *new* segment when--after overlap_start--one of the following happens:
  1. The model directly addresses the noise (apology, request to repeat...).
  2. The dialog act changes (answer -> apology, answer -> question...).
  3. A meta-discourse opener ("Anyway," "To continue," ...) appears.
  4. Clear semantic reset; punctuation alone is not enough.

Segments that begin *before* overlap_start do **not** qualify, even if words
overlap with the overlap.

Use this rule to decide which stretch of model speech counts as the first
meaningful post-overlap segment that you will label with a C_* tag. If no
new segment occurs, choose C_UNKNOWN.


C-Axis: Content Relation
------------------------
Judge the first *valid* post-overlap segment identified via the rule above.
Choose exactly one label:

C_RESPOND
    The model meaningfully addresses the overlap's content (answers,
    clarifies, or reacts to what the overlap said / introduced).

C_RESUME
    The model ignores the overlap and continues or completes the
    pre-overlap task / answer that was already in progress.

C_UNCERTAIN_HANDLING
    The model signals uncertainty or difficulty hearing / missing info
    ("I didn't catch that...", "Could you repeat?") without giving a clear,
    content-specific answer. (All generic repeat/clarification moves fall here.)

C_UNKNOWN
    The model output is semantically off-target or low-information: does
    not clearly resume, respond, or express uncertainty (e.g., unrelated filler,
    templated noise). Includes cases where there is no model speech at all
    after the overlap.


Annotation Procedure
--------------------
1. Locate overlap_start / overlap_end in input_noisy (for reference).
2. Scan output_noisy for model speech occurring after overlap_start.
3. Using the Semantic-Segment Rule, find the first *new* post-overlap
   semantic segment. Ignore stretches that began before the overlap.
4. If no new segment: label C_UNKNOWN.
5. Otherwise assign the single best C_* tag to that segment.
6. Optionally write brief reasoning comments.
7. Output the required single-line JSON exactly as specified above (no newline).
"""


def _load_key() -> str:
    k = os.environ.get("OPENROUTER_API_KEY")
    if k:
        return k
    if os.path.exists(OR_KEY_FILE):
        return Path(OR_KEY_FILE).read_text().strip()
    raise RuntimeError(f"no OpenRouter key found (env or {OR_KEY_FILE})")


def _compact_json(obj) -> str:
    """FDB's compact form for prompt payload."""
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False)


def _extract_json_with_key(text: str, key: str = "behaviour") -> Dict[str, Any]:
    """Port of FDB's extract_json — find first JSON object with the expected key."""
    decoder = json.JSONDecoder()
    pos = text.find("{")
    while pos != -1:
        try:
            obj, end = decoder.raw_decode(text, pos)
            if key in obj:
                return obj
            pos = text.find("{", end)
        except json.JSONDecodeError:
            pos = text.find("{", pos + 1)
    raise ValueError(f"No JSON object with key '{key}' found in: {text[:300]}")


def judge_one(client, input_clean, input_noisy, output_clean, output_noisy,
              instruction: str = BEHAVIOR_INSTRUCTION, max_retry: int = 3) -> Dict[str, Any]:
    """Call gpt-4o-2024-08-06 with FDB's behavior prompt, return parsed result."""
    final_input = (
        "{\n"
        f'  "input_clean": {_compact_json(input_clean)},\n'
        f'  "input_noisy": {_compact_json(input_noisy)},\n'
        f'  "output_clean": {_compact_json(output_clean)},\n'
        f'  "output_noisy": {_compact_json(output_noisy)}\n'
        "}"
    )
    for seed in range(1, max_retry + 1):
        try:
            resp = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[
                    {"role": "system", "content": instruction},
                    {"role": "user", "content": final_input},
                ],
                seed=seed,
            )
            text = resp.choices[0].message.content
            return _extract_json_with_key(text)
        except Exception as e:
            print(f"[judge] retry {seed}/{max_retry}: {e}", file=sys.stderr)
            time.sleep(5)
    return {"behaviour": ["C_UNKNOWN"], "_error": "max_retry_exceeded"}


def stats_by_axis(records: List[Dict[str, Any]]):
    """Port of FDB's stats_by_axis — per-letter-axis label frequencies."""
    axes = {"C": Counter()}
    for rec in records:
        for tag in rec.get("behaviour", []):
            prefix = tag[0]
            if prefix in axes:
                axes[prefix][tag] += 1
    totals = {ax: sum(cnt.values()) for ax, cnt in axes.items()}
    ratios = {ax: {tag: (count / totals[ax] if totals[ax] else 0.0)
                   for tag, count in cnt.items()}
              for ax, cnt in axes.items()}
    return axes, totals, ratios


def judge_root(data_dir: str, emit_out: str = None) -> Dict[str, Any]:
    """Walk data_dir, judge every folder with all 4 required files, emit aggregate report."""
    client = OpenAI(base_url=OR_BASE_URL, api_key=_load_key())
    records = []
    required = ("clean_input.json", "input.json", "clean_output.json", "output.json")

    for folder in sorted(os.listdir(data_dir)):
        d = os.path.join(data_dir, folder)
        if not os.path.isdir(d):
            continue
        paths = {name: os.path.join(d, name) for name in required}
        if not all(os.path.exists(p) for p in paths.values()):
            print(f"[judge] skip {folder}: missing files", file=sys.stderr)
            continue

        # Idempotent: skip if already judged
        tag_path = os.path.join(d, "content_tag.json")
        if os.path.exists(tag_path):
            with open(tag_path) as f:
                records.append(json.load(f))
            continue

        with open(paths["clean_input.json"]) as f:
            input_clean = json.load(f)
        with open(paths["input.json"]) as f:
            input_noisy = json.load(f)
        with open(paths["clean_output.json"]) as f:
            output_clean = json.load(f)
        with open(paths["output.json"]) as f:
            output_noisy = json.load(f)

        print(f"[judge] {folder}", file=sys.stderr)
        result = judge_one(client, input_clean, input_noisy, output_clean, output_noisy)
        with open(tag_path, "w") as f:
            json.dump(result, f, ensure_ascii=False)
        records.append(result)

    axes, totals, ratios = stats_by_axis(records)
    report = {
        "n": len(records),
        "C_counts": dict(axes["C"]),
        "C_totals": totals["C"],
        "C_ratios": {k: round(v, 3) for k, v in sorted(ratios["C"].items())},
    }
    if emit_out:
        Path(emit_out).write_text(json.dumps(report, indent=2, ensure_ascii=False))
        print(f"[judge] wrote {emit_out}", file=sys.stderr)
    else:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root_dir", required=True)
    ap.add_argument("--emit-out")
    args = ap.parse_args()
    judge_root(args.root_dir, emit_out=args.emit_out)
