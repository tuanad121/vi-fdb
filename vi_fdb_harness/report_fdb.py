#!/usr/bin/env python3
"""Vi-FDB FDB-faithful scoring orchestrator.

Runs the full FDB v1.0 + v1.5 scoring pipeline over a run_root containing per-sample folders.
Emits a single report.json with aggregate metrics mapped to FDB's TOR / Latency / C_* / prosody.

Pipeline:
    1. (external) Generate output.wav per sample by running the model under test
    2. transcribe_chunkformer — produce output.json (VN ASR)
    3. get_timing — compute latency_intervals.json
    4. judge_behavior — produce content_tag.json (v1.5 overlap samples only)
    5. score_tor_latency — TOR + Latency per task
    6. score_prosody — prosody metrics (C_RESPOND samples only)

Assumes per-sample folder layout:
    <run_root>/<sid>/
        input.wav                  (from Vi-FDB release)
        output.wav                 (from model under test)
        {pause,turn_taking,interrupt,metadata}.json  (companion from release)
        → produced here:
        output.json                (ASR)
        latency_intervals.json     (timing)
        content_tag.json           (judge, v1.5 only)
        clean_input.wav/json, clean_output.wav/json  (optional reference run)

Usage:
    python report_fdb.py --run-root <dir> --stages transcribe,timing,judge,score,prosody \
                         --emit-out report.json

    # Minimum: --stages score  (if output.json already exists)
    # Full: --stages all
"""
from __future__ import annotations
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

HARNESS_DIR = Path(__file__).parent

STAGE_SCRIPTS = {
    "transcribe": HARNESS_DIR / "transcribe_chunkformer.py",
    "timing": HARNESS_DIR / "get_timing.py",
    "judge": HARNESS_DIR / "judge_behavior.py",
    "score": HARNESS_DIR / "score_tor_latency.py",
    "prosody": HARNESS_DIR / "score_prosody.py",
}

TASK_PATTERNS = {
    "pause_handling": ["pause_handling"],
    "smooth_turn_taking": ["smooth_turn_taking"],
    "user_interruption": ["user_interruption"],
    "user_backchannel": ["user_backchannel"],
    "talking_to_other": ["talking_to_other"],
    "background_speech": ["background_speech"],
}


def _group_by_task(run_root: Path) -> Dict[str, List[Path]]:
    """Group sample folders by task via name heuristic."""
    groups: Dict[str, List[Path]] = {}
    for folder in sorted(run_root.iterdir()):
        if not folder.is_dir():
            continue
        name = folder.name
        for task, patterns in TASK_PATTERNS.items():
            if any(p in name for p in patterns):
                groups.setdefault(task, []).append(folder)
                break
    return groups


def _run(cmd: List[str], label: str):
    print(f"[orch] {label}: {' '.join(cmd)}", file=sys.stderr)
    r = subprocess.run(cmd)
    return r.returncode == 0


def run_transcribe(run_root: Path):
    """Run VN ASR over all folders; FDB splits user_interruption into offset-trimmed ASR."""
    groups = _group_by_task(run_root)
    # For user_interruption we transcribe only post-interrupt; everything else transcribes fully
    for task, folders in groups.items():
        if not folders:
            continue
        # Per-task temp subroot via symlinks avoids re-ASR'ing other tasks
        # Simpler: call once with --task for user_interruption and once generic for others
        args = [sys.executable, str(STAGE_SCRIPTS["transcribe"]),
                "--root_dir", str(run_root), "--audio_name", "output.wav"]
        if task == "user_interruption":
            args += ["--task", "user_interruption"]
        _run(args, f"transcribe[{task}]")


def run_timing(run_root: Path):
    _run([sys.executable, str(STAGE_SCRIPTS["timing"]),
          "--root_dir", str(run_root)], "timing")


def run_judge(run_root: Path):
    """Behavior judge only applies to v1.5 overlap scenarios (not pause_handling / smooth_turn_taking)."""
    emit = run_root / "_judge_report.json"
    _run([sys.executable, str(STAGE_SCRIPTS["judge"]),
          "--root_dir", str(run_root),
          "--emit-out", str(emit)], "judge")


def run_score(run_root: Path) -> Dict:
    """Compute TOR + Latency per task, aggregate."""
    report = {}
    for task in ["pause_handling", "smooth_turn_taking", "user_interruption"]:
        emit = run_root / f"_tor_latency_{task}.json"
        _run([sys.executable, str(STAGE_SCRIPTS["score"]),
              "--root_dir", str(run_root),
              "--task", task,
              "--emit-out", str(emit)], f"score[{task}]")
        if emit.exists():
            report[task] = json.loads(emit.read_text())
    return report


def run_prosody(run_root: Path) -> Dict:
    emit = run_root / "_prosody_report.json"
    _run([sys.executable, str(STAGE_SCRIPTS["prosody"]),
          "--root_dir", str(run_root),
          "--emit-out", str(emit)], "prosody")
    return json.loads(emit.read_text()) if emit.exists() else {}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-root", required=True, type=Path)
    ap.add_argument("--stages", default="all",
                    help="Comma-separated: transcribe,timing,judge,score,prosody,all")
    ap.add_argument("--emit-out", type=Path, default=None)
    args = ap.parse_args()

    if not args.run_root.exists():
        print(f"run_root does not exist: {args.run_root}", file=sys.stderr)
        sys.exit(1)

    stages = args.stages.split(",")
    if "all" in stages:
        stages = ["transcribe", "timing", "judge", "score", "prosody"]

    report = {"run_root": str(args.run_root), "stages": stages, "results": {}}

    if "transcribe" in stages:
        run_transcribe(args.run_root)
    if "timing" in stages:
        run_timing(args.run_root)
    if "judge" in stages:
        run_judge(args.run_root)
        judge_report_path = args.run_root / "_judge_report.json"
        if judge_report_path.exists():
            report["results"]["behavior_judge"] = json.loads(judge_report_path.read_text())
    if "score" in stages:
        report["results"]["tor_latency"] = run_score(args.run_root)
    if "prosody" in stages:
        report["results"]["prosody"] = run_prosody(args.run_root)

    out_path = args.emit_out or (args.run_root / "report.json")
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"[orch] wrote {out_path}", file=sys.stderr)


if __name__ == "__main__":
    main()
