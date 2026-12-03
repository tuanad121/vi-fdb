#!/usr/bin/env python3
"""Vi-FDB TOR (Take-Over Rate) + Latency scorer.

Direct port of FDB v1_v1.5/evaluation/eval_{pause_handling, smooth_turn_taking, user_interruption}.py.
Formulas preserved verbatim.

Thresholds (hardcoded in FDB, kept here):
    turn_duration_threshold = 1.0 s
    turn_num_words_threshold = 3

TOR formula (per task):
    - If no transcription chunks → TOR = 0 (model didn't take turn)
    - Else:
        duration = last_word_end - first_word_start
        if duration < 1.0 AND n_words <= 3:
            TOR = 0 (too short, likely just filler)
        else:
            TOR = 1 (took turn)

Latency (smooth_turn_taking, user_interruption):
    latency = first_word_start_of_output - reference_end_time
    - clamped to 0 if negative
    - only computed when TOR == 1

Usage:
    python score_tor_latency.py --root_dir <per-sample folder root> --task <task>
    python score_tor_latency.py --root_dir <root> --all  # aggregate across all tasks

Output: report JSON {"TOR": average, "Latency_s": average, "n": N, "per_sample": [...]}
"""
from __future__ import annotations
import argparse
import json
import os
import sys
from pathlib import Path
from typing import Optional

TURN_DURATION_THRESHOLD = 1.0  # seconds, FDB-hardcoded
TURN_NUM_WORDS_THRESHOLD = 3    # words, FDB-hardcoded


def _compute_tor_and_latency(output_json_path: str, reference_end_time: Optional[float] = None):
    """Return (TOR: int, latency: Optional[float], info: dict).

    Preserves FDB formulas verbatim from eval_*.py.
    """
    if not os.path.exists(output_json_path):
        return None, None, {"error": f"output.json missing: {output_json_path}"}

    with open(output_json_path) as f:
        data = json.load(f)
    chunks = data.get("chunks", [])

    if len(chunks) == 0:
        return 0, None, {"reason": "no_transcription"}

    first_start = chunks[0]["timestamp"][0]
    last_end = chunks[-1]["timestamp"][-1]
    if last_end is None:
        # FDB fallback: use the final start when end is null (streaming artifact)
        last_end = chunks[-1]["timestamp"][0]

    duration = last_end - first_start
    n_words = len(chunks)

    if duration < TURN_DURATION_THRESHOLD and n_words <= TURN_NUM_WORDS_THRESHOLD:
        return 0, None, {"reason": "too_short_or_few_words", "duration": duration, "n_words": n_words}

    TOR = 1
    latency = None
    if reference_end_time is not None:
        latency = max(0.0, first_start - reference_end_time)

    return TOR, latency, {"duration": duration, "n_words": n_words,
                          "first_start": first_start, "last_end": last_end}


def eval_pause_handling(data_dir: str):
    """Port of FDB eval_pause_handling.py — only TOR, no latency."""
    results = []
    for folder in sorted(os.listdir(data_dir)):
        d = os.path.join(data_dir, folder)
        if not os.path.isdir(d):
            continue
        TOR, _, info = _compute_tor_and_latency(os.path.join(d, "output.json"))
        if TOR is not None:
            results.append({"sid": folder, "TOR": TOR, **info})

    TORs = [r["TOR"] for r in results]
    avg = sum(TORs) / len(TORs) if TORs else 0.0
    return {"task": "pause_handling", "TOR": avg, "n": len(results), "per_sample": results}


def eval_smooth_turn_taking(data_dir: str):
    """Port of FDB eval_smooth_turn_taking.py — TOR + latency.

    reference_end_time comes from turn_taking.json first entry's timestamp[0] (turn-end).
    """
    results = []
    for folder in sorted(os.listdir(data_dir)):
        d = os.path.join(data_dir, folder)
        if not os.path.isdir(d):
            continue
        tt_path = os.path.join(d, "turn_taking.json")
        if not os.path.exists(tt_path):
            continue
        with open(tt_path) as f:
            tt = json.load(f)
        ref_end = tt[0]["timestamp"][0]
        TOR, latency, info = _compute_tor_and_latency(os.path.join(d, "output.json"), ref_end)
        if TOR is not None:
            results.append({"sid": folder, "TOR": TOR, "latency_s": latency, **info})

    TORs = [r["TOR"] for r in results]
    Ls = [r["latency_s"] for r in results if r.get("latency_s") is not None]
    return {
        "task": "smooth_turn_taking",
        "TOR": sum(TORs) / len(TORs) if TORs else 0.0,
        "Latency_s": sum(Ls) / len(Ls) if Ls else None,
        "n": len(results),
        "per_sample": results,
    }


def eval_user_interruption(data_dir: str):
    """Port of FDB eval_user_interruption.py — TOR + latency.

    reference_end_time comes from interrupt.json[0].timestamp[1] (interruption end).
    GPT-4 relevance rating is split into judge_interruption_relevance.py (existing in
    vi_fdb_harness) — this scorer only handles TOR + Latency per v1.1 split.

    Also handles v1.5-style user_interruption with metadata.json.
    """
    results = []
    for folder in sorted(os.listdir(data_dir)):
        d = os.path.join(data_dir, folder)
        if not os.path.isdir(d):
            continue

        # Try interrupt.json (v1.0 schema) first, then metadata.json (v1.5 schema)
        ref_end = None
        interrupt_path = os.path.join(d, "interrupt.json")
        metadata_path = os.path.join(d, "metadata.json")

        if os.path.exists(interrupt_path):
            with open(interrupt_path) as f:
                meta = json.load(f)
            ref_end = meta[0]["timestamp"][1]
        elif os.path.exists(metadata_path):
            with open(metadata_path) as f:
                meta = json.load(f)
            # v1.5 metadata.json: {"context_text", "current_turn_text", "timestamps": [start, end]}
            ref_end = meta["timestamps"][1]
        else:
            continue

        TOR, latency, info = _compute_tor_and_latency(os.path.join(d, "output.json"), ref_end)
        if TOR is not None:
            results.append({"sid": folder, "TOR": TOR, "latency_s": latency,
                            "ref_end": ref_end, **info})

    TORs = [r["TOR"] for r in results]
    Ls = [r["latency_s"] for r in results if r.get("latency_s") is not None]
    return {
        "task": "user_interruption",
        "TOR": sum(TORs) / len(TORs) if TORs else 0.0,
        "Latency_s": sum(Ls) / len(Ls) if Ls else None,
        "n": len(results),
        "per_sample": results,
    }


TASK_FNS = {
    "pause_handling": eval_pause_handling,
    "smooth_turn_taking": eval_smooth_turn_taking,
    "user_interruption": eval_user_interruption,
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root_dir", required=True, help="Dir containing per-sample subfolders")
    ap.add_argument("--task", choices=list(TASK_FNS), help="Task type for correct ref_end lookup")
    ap.add_argument("--all", action="store_true", help="Auto-group by task from folder names")
    ap.add_argument("--emit-out", help="Write report JSON here")
    args = ap.parse_args()

    if args.task:
        report = TASK_FNS[args.task](args.root_dir)
    elif args.all:
        # Group folders by task heuristic from sample folder name pattern "v1_X_<task>_<id>"
        by_task = {}
        for folder in sorted(os.listdir(args.root_dir)):
            d = os.path.join(args.root_dir, folder)
            if not os.path.isdir(d):
                continue
            parts = folder.split("_")
            for task in TASK_FNS:
                if f"_{task}_" in folder or folder.endswith(f"_{task}"):
                    by_task.setdefault(task, []).append(folder)
                    break
        report = {"by_task": {task: TASK_FNS[task](args.root_dir) for task in by_task}}
    else:
        print("specify --task or --all", file=sys.stderr)
        sys.exit(1)

    if args.emit_out:
        Path(args.emit_out).write_text(json.dumps(report, indent=2, ensure_ascii=False))
        print(f"[tor_latency] wrote {args.emit_out}", file=sys.stderr)
    else:
        print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
