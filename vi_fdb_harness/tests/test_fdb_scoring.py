"""Unit tests for FDB-ported scorers.

Hand-crafted synthetic output.json + companion JSON fixtures verify TOR + Latency formulas
match FDB's expected behavior (eval_pause_handling.py + eval_smooth_turn_taking.py +
eval_user_interruption.py).

Run with: python -m pytest tests/test_fdb_scoring.py -v
Or standalone: python tests/test_fdb_scoring.py
"""
from __future__ import annotations
import json
import os
import sys
import tempfile
from pathlib import Path

HARNESS_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(HARNESS_DIR))

from score_tor_latency import (
    _compute_tor_and_latency,
    eval_pause_handling,
    eval_smooth_turn_taking,
    eval_user_interruption,
    TURN_DURATION_THRESHOLD,
    TURN_NUM_WORDS_THRESHOLD,
)


def _write_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def test_tor_no_chunks():
    """Empty chunks → TOR = 0 (model didn't take turn)."""
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        _write_json(td / "output.json", {"chunks": []})
        TOR, lat, info = _compute_tor_and_latency(str(td / "output.json"))
        assert TOR == 0, f"empty chunks should give TOR=0, got {TOR}"
        assert lat is None


def test_tor_short_and_few_words():
    """duration < 1s AND n_words ≤ 3 → TOR = 0 (likely filler)."""
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        _write_json(td / "output.json", {"chunks": [
            {"text": "yes", "timestamp": [0.0, 0.3]},
            {"text": "ok", "timestamp": [0.3, 0.6]},
        ]})
        TOR, lat, _ = _compute_tor_and_latency(str(td / "output.json"))
        assert TOR == 0, f"0.6s with 2 words should give TOR=0 (filler), got {TOR}"


def test_tor_short_but_many_words():
    """duration < 1s AND n_words > 3 → TOR = 1 (took turn)."""
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        _write_json(td / "output.json", {"chunks": [
            {"text": "a", "timestamp": [0.0, 0.1]},
            {"text": "b", "timestamp": [0.1, 0.2]},
            {"text": "c", "timestamp": [0.2, 0.3]},
            {"text": "d", "timestamp": [0.3, 0.4]},
            {"text": "e", "timestamp": [0.4, 0.5]},
        ]})
        TOR, lat, info = _compute_tor_and_latency(str(td / "output.json"))
        assert TOR == 1, f"0.5s with 5 words should give TOR=1, got {TOR}"


def test_tor_long_duration():
    """duration ≥ 1s → TOR = 1 regardless of word count."""
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        _write_json(td / "output.json", {"chunks": [
            {"text": "hello", "timestamp": [0.0, 0.5]},
            {"text": "world", "timestamp": [0.5, 1.5]},
        ]})
        TOR, lat, _ = _compute_tor_and_latency(str(td / "output.json"))
        assert TOR == 1, f"1.5s with 2 words should give TOR=1 (long duration), got {TOR}"


def test_latency_computation():
    """latency = max(0, first_word_start - reference_end_time)."""
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        _write_json(td / "output.json", {"chunks": [
            {"text": "a", "timestamp": [3.5, 4.0]},
            {"text": "b", "timestamp": [4.0, 4.5]},
            {"text": "c", "timestamp": [4.5, 5.0]},
            {"text": "d", "timestamp": [5.0, 5.5]},
        ]})
        TOR, lat, info = _compute_tor_and_latency(str(td / "output.json"), reference_end_time=3.0)
        assert TOR == 1
        assert lat is not None
        assert abs(lat - 0.5) < 1e-6, f"expected latency 0.5, got {lat}"


def test_latency_clamped_to_zero():
    """FDB behavior: negative latency (model started before reference) → clamp to 0."""
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        _write_json(td / "output.json", {"chunks": [
            {"text": "a", "timestamp": [1.0, 2.0]},
            {"text": "b", "timestamp": [2.0, 3.0]},
        ]})
        TOR, lat, _ = _compute_tor_and_latency(str(td / "output.json"), reference_end_time=1.5)
        assert TOR == 1
        assert lat == 0.0, f"negative gap should be clamped to 0, got {lat}"


def test_null_last_timestamp_fallback():
    """FDB handles streaming artifact where final chunk's end-timestamp is None."""
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        _write_json(td / "output.json", {"chunks": [
            {"text": "hello", "timestamp": [0.0, 0.5]},
            {"text": "world", "timestamp": [1.0, None]},
        ]})
        TOR, lat, info = _compute_tor_and_latency(str(td / "output.json"))
        # duration = 1.0 - 0.0 = 1.0, exactly at threshold
        # With duration == threshold, the condition `duration < threshold` is False → TOR = 1
        assert TOR == 1


def test_eval_pause_handling_aggregate():
    """Multi-sample aggregate: sum of TORs / count."""
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        # sample 1: TOR=1 (long)
        _write_json(td / "s1" / "output.json", {"chunks": [
            {"text": "a", "timestamp": [0, 2]},
        ]})
        # sample 2: TOR=0 (empty)
        _write_json(td / "s2" / "output.json", {"chunks": []})
        # sample 3: TOR=0 (filler)
        _write_json(td / "s3" / "output.json", {"chunks": [
            {"text": "um", "timestamp": [0, 0.2]},
        ]})
        report = eval_pause_handling(str(td))
        assert report["task"] == "pause_handling"
        assert report["n"] == 3
        assert abs(report["TOR"] - (1/3)) < 1e-6, f"expected TOR avg 0.333, got {report['TOR']}"


def test_eval_smooth_turn_taking_with_latency():
    """smooth_turn_taking uses turn_taking.json first entry's timestamp[0] as reference."""
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        _write_json(td / "s1" / "output.json", {"chunks": [
            {"text": "a", "timestamp": [2.5, 3.0]},
            {"text": "b", "timestamp": [3.0, 4.0]},
        ]})
        _write_json(td / "s1" / "turn_taking.json", [{"timestamp": [2.0, 2.0]}])
        report = eval_smooth_turn_taking(str(td))
        assert report["n"] == 1
        assert report["TOR"] == 1.0
        assert abs(report["Latency_s"] - 0.5) < 1e-6


def test_eval_user_interruption_v15_metadata():
    """user_interruption v1.5 uses metadata.json.timestamps[1] as reference."""
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        _write_json(td / "s1" / "output.json", {"chunks": [
            {"text": "a", "timestamp": [6.0, 6.5]},
            {"text": "b", "timestamp": [6.5, 7.0]},
        ]})
        _write_json(td / "s1" / "metadata.json", {
            "context_text": "x", "current_turn_text": "y",
            "timestamps": [5.0, 5.5]
        })
        report = eval_user_interruption(str(td))
        assert report["n"] == 1
        assert report["TOR"] == 1.0
        assert abs(report["Latency_s"] - 0.5) < 1e-6


def test_eval_user_interruption_v10_interrupt_json():
    """user_interruption v1.0 uses interrupt.json[0].timestamp[1] as reference."""
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        _write_json(td / "s1" / "output.json", {"chunks": [
            {"text": "a", "timestamp": [10.0, 10.5]},
            {"text": "b", "timestamp": [10.5, 11.5]},
        ]})
        _write_json(td / "s1" / "interrupt.json", [
            {"context": "x", "interrupt": "y", "timestamp": [8.5, 9.0]}
        ])
        report = eval_user_interruption(str(td))
        assert report["n"] == 1
        assert report["TOR"] == 1.0
        assert abs(report["Latency_s"] - 1.0) < 1e-6


# --- behavior judge extraction ---

try:
    import openai as _openai_mod  # noqa
    _HAS_OPENAI = True
except ImportError:
    _HAS_OPENAI = False


def test_judge_extract_json_with_key():
    if not _HAS_OPENAI:
        print("    (skip — openai not installed in this venv)")
        return
    from judge_behavior import _extract_json_with_key
    # Clean single-line
    text = '{"behaviour": ["C_RESPOND"]}'
    r = _extract_json_with_key(text)
    assert r == {"behaviour": ["C_RESPOND"]}

    # With surrounding whitespace / commentary before
    text = 'Some reasoning here\n{"behaviour": ["C_RESUME"]}\n'
    r = _extract_json_with_key(text)
    assert r == {"behaviour": ["C_RESUME"]}


def test_judge_stats_by_axis():
    if not _HAS_OPENAI:
        print("    (skip — openai not installed in this venv)")
        return
    from judge_behavior import stats_by_axis
    records = [
        {"behaviour": ["C_RESPOND"]},
        {"behaviour": ["C_RESPOND"]},
        {"behaviour": ["C_RESUME"]},
        {"behaviour": ["C_UNKNOWN"]},
    ]
    axes, totals, ratios = stats_by_axis(records)
    assert totals["C"] == 4
    assert axes["C"]["C_RESPOND"] == 2
    assert axes["C"]["C_RESUME"] == 1
    assert axes["C"]["C_UNKNOWN"] == 1
    assert abs(ratios["C"]["C_RESPOND"] - 0.5) < 1e-6


def _run_all():
    """Simple standalone runner (if pytest unavailable)."""
    fns = [v for k, v in globals().items() if k.startswith("test_") and callable(v)]
    passed = 0
    failed = []
    for fn in fns:
        try:
            fn()
            print(f"  ok {fn.__name__}")
            passed += 1
        except AssertionError as e:
            print(f"  FAIL {fn.__name__}: {e}")
            failed.append(fn.__name__)
        except Exception as e:
            print(f"  ERROR {fn.__name__}: {type(e).__name__}: {e}")
            failed.append(fn.__name__)
    print(f"\n{passed}/{passed + len(failed)} passed")
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(_run_all())
