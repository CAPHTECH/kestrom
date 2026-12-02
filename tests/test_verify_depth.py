"""Unit and CLI tests for `kestrom-verify depth` (`bypass`, `scaling`, `speculative`).

Pure-Python + pytest tests (no MLX, transformers, or external experiment repo required).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from kestrom_verify import depth, report

REPO_ROOT = Path(__file__).resolve().parents[1]
VERIFY_DIR = REPO_ROOT / "verify"


def _write_jsonl(path: Path, rows: list[dict], *, allow_nan: bool = False) -> Path:
    text = "\n".join(json.dumps(r, allow_nan=allow_nan) for r in rows) + "\n"
    path.write_text(text, encoding="utf-8")
    return path


def _write_json(path: Path, obj: object, *, allow_nan: bool = False) -> Path:
    path.write_text(json.dumps(obj, indent=1, allow_nan=allow_nan), encoding="utf-8")
    return path


def _verdict_by_code(r: dict) -> dict[str, tuple[int, int, bool]]:
    return {name.split()[0]: (n, of, ok) for name, n, of, ok in report.verdict(r)}


def _run_cli(*args: str, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{VERIFY_DIR}{os.pathsep}{existing}" if existing else str(VERIFY_DIR)
    return subprocess.run(
        [sys.executable, "-m", "kestrom_verify", *args],
        cwd=str(cwd) if cwd is not None else str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def _sample_bypass_rows(with_logits: bool = False):
    base1 = [
        {"id": "out_0", "finish": "stop", "tokens": [10, 11, 12]},
        {"id": "out_1", "finish": "length", "tokens": [20, 21, 22, 23]},
        {"id": "in_nf", "finish": "stop", "tokens": [30, 31]},
        {"id": "in_f0", "finish": "stop", "tokens": [40, 41, 42]},
        {"id": "in_f2", "finish": "stop", "tokens": [50, 51, 52, 53, 54]},
        {"id": "in_same", "finish": "stop", "tokens": [60, 61, 62]},
    ]
    base2 = [dict(r) for r in base1]
    if with_logits:
        for r in base2:
            r["max_abs_logit_diff"] = 0.0
    looped = [
        {"id": "out_0", "finish": "stop", "tokens": [10, 11, 12], "events": []},
        {"id": "out_1", "finish": "length", "tokens": [20, 21, 22, 23], "events": []},
        {"id": "in_nf", "finish": "stop", "tokens": [30, 31], "events": []},
        {"id": "in_f0", "finish": "stop", "tokens": [99, 41, 42], "events": [0, 2]},
        {"id": "in_f2", "finish": "stop", "tokens": [50, 51, 52, 88, 54], "events": [2, 4]},
        {"id": "in_same", "finish": "stop", "tokens": [60, 61, 62], "events": [1]},
    ]
    if with_logits:
        looped[0]["max_abs_logit_diff"] = 0.0
        looped[1]["max_abs_logit_diff"] = 0.0
        looped[2]["max_abs_logit_diff"] = 0.0
        looped[4]["pre_event_max_abs_logit_diff"] = 0.0
        looped[5]["pre_event_max_abs_logit_diff"] = 0.0
    outside_ids = ["out_0", "out_1"]
    return base1, base2, looped, outside_ids


# ---------------------------------------------------------------------------
# depth bypass
# ---------------------------------------------------------------------------


def test_bypass_pass_without_and_with_logit_diff(tmp_path):
    # Case A: no logit fields
    b1, b2, lp, outs = _sample_bypass_rows(with_logits=False)
    out_a = tmp_path / "bypass_a.json"
    depth.bypass(
        _write_jsonl(tmp_path / "a_b1.jsonl", b1),
        _write_jsonl(tmp_path / "a_b2.jsonl", b2),
        _write_jsonl(tmp_path / "a_lp.jsonl", lp),
        _write_json(tmp_path / "a_out.json", outs),
        out_a,
    )
    ra = report.read(out_a)
    va = _verdict_by_code(ra)
    assert set(va.keys()) == {"U0", "G2", "B1"}
    assert all(ok for _, _, ok in va.values())
    assert ra["depth_bypass"]["logit_checks_present"] is False
    assert ra["depth_bypass"]["prompts"] == 6
    assert ra["depth_bypass"]["outside_prompts"] == 2
    assert ra["depth_bypass"]["outside_exact"] == 2
    assert ra["depth_bypass"]["non_firing_prompts"] == 3
    assert ra["depth_bypass"]["non_firing_exact"] == 3
    assert ra["depth_bypass"]["same"] == 4
    assert ra["depth_bypass"]["events in the looped outputs"] == 5
    assert ra["depth_bypass"]["max_logit_diff"] is None  # nothing measured
    assert ra["depth_bypass"]["max_pre_event_logit_diff"] is None

    # Case B: with exact 0.0 logit diffs on outside, non-firing, pre-event, and base2
    b1, b2, lp, outs = _sample_bypass_rows(with_logits=True)
    out_b = tmp_path / "bypass_b.json"
    depth.bypass(
        _write_jsonl(tmp_path / "b_b1.jsonl", b1),
        _write_jsonl(tmp_path / "b_b2.jsonl", b2),
        _write_jsonl(tmp_path / "b_lp.jsonl", lp),
        _write_json(tmp_path / "b_out.json", outs),
        out_b,
    )
    rb = report.read(out_b)
    vb = _verdict_by_code(rb)
    assert set(vb.keys()) == {"U0", "G2", "B1", "B1_logit"}
    assert all(ok for _, _, ok in vb.values())
    db = rb["depth_bypass"]
    assert db["logit_checks_present"] is True
    assert db["logit_required"] == 5  # 2 outside + 1 non-firing inside + 2 pre-event (min(events) > 0)
    assert db["logit_exact"] == 5
    assert db["outside_logit_exact"] == 2
    assert db["pre_event_required"] == 2
    assert db["pre_event_logit_exact"] == 2
    assert db["max_logit_diff"] == 0.0
    assert db["max_pre_event_logit_diff"] == 0.0


def test_bypass_fail_outside_token_mismatch(tmp_path):
    b1, b2, lp, outs = _sample_bypass_rows()
    lp[0]["tokens"] = [10, 999, 12]  # 1-token drift on outside prompt
    out = tmp_path / "report.json"
    with pytest.raises(SystemExit) as exc:
        depth.bypass(
            _write_jsonl(tmp_path / "b1.jsonl", b1),
            _write_jsonl(tmp_path / "b2.jsonl", b2),
            _write_jsonl(tmp_path / "lp.jsonl", lp),
            _write_json(tmp_path / "out.json", outs),
            out,
        )
    assert exc.value.code == 1
    r = report.read(out)
    v = _verdict_by_code(r)
    assert v["U0"][2] is True
    assert v["G2"] == (5, 6, False)
    assert v["B1"] == (1, 2, False)
    assert r["depth_bypass"]["outside_same"] == 1
    assert r["depth_bypass"]["outside_events_empty"] == 2


def test_bypass_fail_outside_finish_mismatch(tmp_path):
    b1, b2, lp, outs = _sample_bypass_rows()
    lp[0]["finish"] = "length"  # same tokens, different finish ("stop" vs "length")
    out = tmp_path / "report.json"
    with pytest.raises(SystemExit) as exc:
        depth.bypass(
            _write_jsonl(tmp_path / "b1.jsonl", b1),
            _write_jsonl(tmp_path / "b2.jsonl", b2),
            _write_jsonl(tmp_path / "lp.jsonl", lp),
            _write_json(tmp_path / "out.json", outs),
            out,
        )
    assert exc.value.code == 1
    r = report.read(out)
    v = _verdict_by_code(r)
    assert v["B1"] == (1, 2, False)
    assert v["G2"] == (5, 6, False)


def test_bypass_fail_outside_false_firing(tmp_path):
    b1, b2, lp, outs = _sample_bypass_rows()
    lp[1]["events"] = [0]  # tokens identical, but gate fired on outside prompt
    out = tmp_path / "report.json"
    with pytest.raises(SystemExit) as exc:
        depth.bypass(
            _write_jsonl(tmp_path / "b1.jsonl", b1),
            _write_jsonl(tmp_path / "b2.jsonl", b2),
            _write_jsonl(tmp_path / "lp.jsonl", lp),
            _write_json(tmp_path / "out.json", outs),
            out,
        )
    assert exc.value.code == 1
    r = report.read(out)
    v = _verdict_by_code(r)
    assert v["G2"][2] is True
    assert v["B1"] == (1, 2, False)
    assert r["depth_bypass"]["outside_same"] == 2
    assert r["depth_bypass"]["outside_events_empty"] == 1


def test_bypass_fail_outside_small_logit_drift(tmp_path):
    b1, b2, lp, outs = _sample_bypass_rows(with_logits=True)
    lp[0]["max_abs_logit_diff"] = 1e-5
    out = tmp_path / "report.json"
    with pytest.raises(SystemExit) as exc:
        depth.bypass(
            _write_jsonl(tmp_path / "b1.jsonl", b1),
            _write_jsonl(tmp_path / "b2.jsonl", b2),
            _write_jsonl(tmp_path / "lp.jsonl", lp),
            _write_json(tmp_path / "out.json", outs),
            out,
        )
    assert exc.value.code == 1
    r = report.read(out)
    v = _verdict_by_code(r)
    assert v["B1"][2] is True
    assert v["B1_logit"] == (4, 5, False)
    assert r["depth_bypass"]["outside_logit_exact"] == 1
    assert r["depth_bypass"]["max_logit_diff"] == pytest.approx(1e-5)


@pytest.mark.parametrize("bad_mode", ["missing", "none", "nan"])
def test_bypass_fail_outside_missing_or_nan_logit_diff(tmp_path, bad_mode):
    b1, b2, lp, outs = _sample_bypass_rows(with_logits=True)
    if bad_mode == "missing":
        del lp[0]["max_abs_logit_diff"]
    elif bad_mode == "none":
        lp[0]["max_abs_logit_diff"] = None
    else:
        lp[0]["max_abs_logit_diff"] = float("nan")
    out = tmp_path / "report.json"
    with pytest.raises(SystemExit) as exc:
        depth.bypass(
            _write_jsonl(tmp_path / "b1.jsonl", b1),
            _write_jsonl(tmp_path / "b2.jsonl", b2),
            _write_jsonl(tmp_path / "lp.jsonl", lp, allow_nan=True),
            _write_json(tmp_path / "out.json", outs),
            out,
        )
    assert exc.value.code == 1
    # Report must still be strict RFC-8259 JSON (no NaN)
    raw = out.read_text(encoding="utf-8")
    assert "NaN" not in raw
    r = json.loads(raw)
    v = _verdict_by_code(r)
    assert v["B1_logit"] == (4, 5, False)
    assert r["depth_bypass"]["max_logit_diff"] is None


def test_bypass_fail_non_firing_inside_logit_drift(tmp_path):
    b1, b2, lp, outs = _sample_bypass_rows(with_logits=True)
    lp[2]["max_abs_logit_diff"] = 1e-6  # in_nf has events == []
    out = tmp_path / "report.json"
    with pytest.raises(SystemExit) as exc:
        depth.bypass(
            _write_jsonl(tmp_path / "b1.jsonl", b1),
            _write_jsonl(tmp_path / "b2.jsonl", b2),
            _write_jsonl(tmp_path / "lp.jsonl", lp),
            _write_json(tmp_path / "out.json", outs),
            out,
        )
    assert exc.value.code == 1
    r = report.read(out)
    v = _verdict_by_code(r)
    assert v["B1"][2] is True
    assert v["B1_logit"] == (4, 5, False)
    row_nf = next(x for x in r["depth_rows"] if x["id"] == "in_nf")
    assert row_nf["logit_ok"] is False
    assert r["depth_bypass"]["max_logit_diff"] == pytest.approx(1e-6)  # non-firing rows count in the maximum


@pytest.mark.parametrize("bad_val", [1e-5, None, float("nan")])
def test_bypass_fail_pre_event_logit_drift_and_nan(tmp_path, bad_val):
    b1, b2, lp, outs = _sample_bypass_rows(with_logits=True)
    lp[4]["pre_event_max_abs_logit_diff"] = bad_val  # in_f2 has min(events) == 2 > 0
    out = tmp_path / "report.json"
    with pytest.raises(SystemExit) as exc:
        depth.bypass(
            _write_jsonl(tmp_path / "b1.jsonl", b1),
            _write_jsonl(tmp_path / "b2.jsonl", b2),
            _write_jsonl(tmp_path / "lp.jsonl", lp, allow_nan=True),
            _write_json(tmp_path / "out.json", outs),
            out,
        )
    assert exc.value.code == 1
    r = report.read(out)
    v = _verdict_by_code(r)
    assert v["B1_logit"] == (4, 5, False)
    assert r["depth_bypass"]["pre_event_required"] == 2
    assert r["depth_bypass"]["pre_event_logit_exact"] == 1
    if isinstance(bad_val, float) and bad_val == 1e-5:
        assert r["depth_bypass"]["max_pre_event_logit_diff"] == pytest.approx(1e-5)
    else:
        assert r["depth_bypass"]["max_pre_event_logit_diff"] is None


def test_bypass_fail_g2_before_first_event(tmp_path):
    b1, b2, lp, outs = _sample_bypass_rows()
    lp[4]["tokens"] = [50, 999, 52, 88, 54]  # diverges at index 1 < min(events)=2
    out = tmp_path / "report.json"
    with pytest.raises(SystemExit) as exc:
        depth.bypass(
            _write_jsonl(tmp_path / "b1.jsonl", b1),
            _write_jsonl(tmp_path / "b2.jsonl", b2),
            _write_jsonl(tmp_path / "lp.jsonl", lp),
            _write_json(tmp_path / "out.json", outs),
            out,
        )
    assert exc.value.code == 1
    r = report.read(out)
    v = _verdict_by_code(r)
    assert v["G2"] == (5, 6, False)
    row = next(x for x in r["depth_rows"] if x["id"] == "in_f2")
    assert row["first difference"] == 1
    assert row["in the range"] is False


def test_bypass_fail_u0_token_and_logit(tmp_path):
    # Token mismatch between base1 and base2
    b1, b2, lp, outs = _sample_bypass_rows()
    b2[2]["tokens"] = [30, 99]
    out1 = tmp_path / "u0_tok.json"
    with pytest.raises(SystemExit) as exc1:
        depth.bypass(
            _write_jsonl(tmp_path / "t_b1.jsonl", b1),
            _write_jsonl(tmp_path / "t_b2.jsonl", b2),
            _write_jsonl(tmp_path / "t_lp.jsonl", lp),
            _write_json(tmp_path / "t_out.json", outs),
            out1,
        )
    assert exc1.value.code == 1
    r1 = report.read(out1)
    assert _verdict_by_code(r1)["U0"][2] is False

    # Non-zero logit diff on base2 even with identical tokens
    b1, b2, lp, outs = _sample_bypass_rows(with_logits=True)
    b2[0]["max_abs_logit_diff"] = 1e-6
    out2 = tmp_path / "u0_ld.json"
    with pytest.raises(SystemExit) as exc2:
        depth.bypass(
            _write_jsonl(tmp_path / "l_b1.jsonl", b1),
            _write_jsonl(tmp_path / "l_b2.jsonl", b2),
            _write_jsonl(tmp_path / "l_lp.jsonl", lp),
            _write_json(tmp_path / "l_out.json", outs),
            out2,
        )
    assert exc2.value.code == 1
    r2 = report.read(out2)
    assert _verdict_by_code(r2)["U0"][2] is False


def test_bypass_validation_errors(tmp_path):
    b1, b2, lp, outs = _sample_bypass_rows()
    f_b1 = _write_jsonl(tmp_path / "b1.jsonl", b1)
    f_b2 = _write_jsonl(tmp_path / "b2.jsonl", b2)
    f_lp = _write_jsonl(tmp_path / "lp.jsonl", lp)
    f_out = _write_json(tmp_path / "out.json", outs)

    # Negative event
    lp_neg = [dict(r) for r in lp]
    lp_neg[3]["events"] = [-1]
    with pytest.raises(SystemExit, match="non-negative integers"):
        depth.bypass(f_b1, f_b2, _write_jsonl(tmp_path / "lp_neg.jsonl", lp_neg), f_out, tmp_path / "r1.json")

    # Unknown outside ID
    with pytest.raises(SystemExit, match="outside ids not found"):
        depth.bypass(f_b1, f_b2, f_lp, _write_json(tmp_path / "out_unk.json", ["out_0", "ghost"]), tmp_path / "r2.json")

    # Duplicate outside ID
    with pytest.raises(SystemExit, match="duplicate outside"):
        depth.bypass(f_b1, f_b2, f_lp, _write_json(tmp_path / "out_dup.json", ["out_0", "out_0"]), tmp_path / "r3.json")

    # Non-list outside IDs
    with pytest.raises(SystemExit, match="JSON list"):
        depth.bypass(f_b1, f_b2, f_lp, _write_json(tmp_path / "out_dict.json", {"out_0": True}), tmp_path / "r4.json")

    # Mismatched prompt IDs
    lp_mis = [dict(r) for r in lp]
    lp_mis[0]["id"] = "other_0"
    with pytest.raises(SystemExit, match="same prompts"):
        depth.bypass(f_b1, f_b2, _write_jsonl(tmp_path / "lp_mis.jsonl", lp_mis), f_out, tmp_path / "r5.json")

    # Non-finite base2 max_abs_logit_diff
    b2_nan = [dict(r) for r in b2]
    b2_nan[0]["max_abs_logit_diff"] = float("inf")
    with pytest.raises(SystemExit, match="non-finite max_abs_logit_diff"):
        depth.bypass(
            f_b1,
            _write_jsonl(tmp_path / "b2_nan.jsonl", b2_nan, allow_nan=True),
            f_lp,
            f_out,
            tmp_path / "r6.json",
        )


def test_bypass_cli_end_to_end(tmp_path):
    b1, b2, lp, outs = _sample_bypass_rows(with_logits=True)
    f_b1 = _write_jsonl(tmp_path / "b1.jsonl", b1)
    f_b2 = _write_jsonl(tmp_path / "b2.jsonl", b2)
    f_lp = _write_jsonl(tmp_path / "lp.jsonl", lp)
    f_out = _write_json(tmp_path / "out.json", outs)
    rep = tmp_path / "cli_bypass.json"

    proc = _run_cli("depth", "bypass", str(f_b1), str(f_b2), str(f_lp), str(f_out), "none", str(rep))
    assert proc.returncode == 0, proc.stderr
    assert "B1_logit" in proc.stdout and "5 of 5 PASS" in proc.stdout
    assert rep.exists()

    # Failing run via CLI returns exit code 1
    lp[0]["max_abs_logit_diff"] = 1e-4
    f_lp_bad = _write_jsonl(tmp_path / "lp_bad.jsonl", lp)
    rep_bad = tmp_path / "cli_bypass_bad.json"
    proc_bad = _run_cli("depth", "bypass", str(f_b1), str(f_b2), str(f_lp_bad), str(f_out), "none", str(rep_bad))
    assert proc_bad.returncode == 1
    assert "B1_logit" in proc_bad.stdout and "4 of 5 FAIL" in proc_bad.stdout
    assert rep_bad.exists()


# ---------------------------------------------------------------------------
# depth scaling
# ---------------------------------------------------------------------------


def test_scaling_explicit_scores_gain_regress_ntr_by_class_and_outside_exclusion(tmp_path):
    # 6 task prompts (3 logic, 3 arith) + 2 outside prompts (one omitted, one explicit base_right=None)
    base_rows = [
        {"id": "l0", "cls": "logic", "finish": "stop", "tokens": [1, 2, 3]},
        {"id": "l1", "cls": "logic", "finish": "stop", "tokens": [1, 2, 3]},
        {"id": "l2", "cls": "logic", "finish": "stop", "tokens": [1, 2, 3]},
        {"id": "a0", "cls": "arith", "finish": "stop", "tokens": [1, 2, 3, 4]},
        {"id": "a1", "cls": "arith", "finish": "stop", "tokens": [1, 2, 3, 4]},
        {"id": "a2", "cls": "arith", "finish": "length", "tokens": [1, 2, 3, 4, 5]},
        {"id": "out_omit", "cls": "outside", "finish": "stop", "tokens": [9]},
        {"id": "out_null", "cls": "outside", "finish": "stop", "tokens": [9]},
    ]
    t2_rows = [dict(r, tokens=[1, 2]) for r in base_rows]
    t4_rows = [dict(r, tokens=[1, 2, 3]) for r in base_rows]
    t4_rows[5]["finish"] = "stop"  # a2: the cut-off base output now stops
    t8_rows = [dict(r, tokens=[1, 2, 3, 4, 5]) for r in base_rows]

    f_base = _write_jsonl(tmp_path / "base.jsonl", base_rows)
    _write_jsonl(tmp_path / "t2.jsonl", t2_rows)
    _write_jsonl(tmp_path / "t4.jsonl", t4_rows)
    _write_jsonl(tmp_path / "t8.jsonl", t8_rows)

    spec = _write_json(
        tmp_path / "spec.json",
        [
            {"label": "T2", "T": 2, "path": "t2.jsonl"},
            {"label": "T4", "T": 4, "path": "t4.jsonl"},
            {"label": "T8", "T": 8, "path": "t8.jsonl"},
        ],
    )
    scores = _write_json(
        tmp_path / "scores.json",
        {
            "l0": {"cls": "logic", "base_right": True, "by_label": {"T2": True, "T4": True, "T8": False}},
            "l1": {"cls": "logic", "base_right": False, "by_label": {"T2": True, "T4": True, "T8": False}},
            "l2": {"cls": "logic", "base_right": False, "by_label": {"T2": False, "T4": True, "T8": False}},
            "a0": {"cls": "arith", "base_right": True, "by_label": {"T2": True, "T4": False, "T8": False}},
            "a1": {"cls": "arith", "base_right": True, "by_label": {"T2": True, "T4": True, "T8": True}},
            "a2": {"cls": "arith", "base_right": False, "by_label": {"T2": False, "T4": True, "T8": False}},
            "out_null": {"cls": "outside", "base_right": None},
        },
    )
    out = tmp_path / "scaling.json"
    depth.scaling(f_base, spec, scores, out)
    r = report.read(out)
    ds = r["depth_scaling"]
    mf = r["monotonicity_flags"]

    assert ds["total"] == 6
    assert ds["base_right"] == 3
    assert ds["base_cutoff_count"] == 1
    assert ds["base_cutoff_free_total"] == 5
    assert ds["base_cutoff_free_right"] == 3
    assert ds["best_label"] == "T4"
    assert ds["best_right"] == 5

    d_t2 = ds["depths"]["T2"]
    assert d_t2["right"] == 4
    assert d_t2["gained_ids"] == ["l1"]
    assert d_t2["regressed_ids"] == []
    assert d_t2["net_gain"] == 1
    assert d_t2["neg_transfer_rate"] == 0.0

    d_t4 = ds["depths"]["T4"]
    assert d_t4["right"] == 5
    assert d_t4["gained_ids"] == ["l1", "l2", "a2"]
    assert d_t4["regressed_ids"] == ["a0"]
    assert d_t4["net_gain"] == 2
    assert d_t4["neg_transfer_rate"] == pytest.approx(0.3333)
    assert d_t4["cutoff_resolved_gains"] == ["a2"]
    assert d_t4["cutoff_free_net_gain"] == 1  # +2 (l1, l2) -1 (a0)
    assert d_t4["by_class"]["logic"]["gained"] == 2
    assert d_t4["by_class"]["arith"]["regressed"] == 1

    d_t8 = ds["depths"]["T8"]
    assert d_t8["right"] == 1
    assert d_t8["regressed_ids"] == ["l0", "a0"]
    assert d_t8["neg_transfer_rate"] == pytest.approx(0.6667)

    assert len(mf["non_monotonic_depths"]) == 1
    assert mf["non_monotonic_depths"][0]["label"] == "T8"
    assert mf["non_monotonic_depths"][0]["prev_label"] == "T4"
    assert mf["non_monotonic_depths"][0]["drop"] == 4

    ntr_labels = [x["label"] for x in mf["high_neg_transfer_depths"]]
    assert ntr_labels == ["T4", "T8"]
    assert mf["cutoff_only_gain_depths"] == []


def test_scaling_cutoff_only_gain_vs_cutoff_free_pure_gain(tmp_path):
    base_rows = [
        {"id": "p_cut", "cls": "logic", "finish": "length", "tokens": [1, 2, 3], "right": False},
        {"id": "p_cf1", "cls": "logic", "finish": "stop", "tokens": [1, 2], "right": False},
        {"id": "p_cf2", "cls": "logic", "finish": "stop", "tokens": [1, 2], "right": True},
    ]
    t2_cut = [
        {"id": "p_cut", "cls": "logic", "finish": "stop", "tokens": [1, 2], "right": True},
        {"id": "p_cf1", "cls": "logic", "finish": "stop", "tokens": [1, 2], "right": False},
        {"id": "p_cf2", "cls": "logic", "finish": "stop", "tokens": [1, 2], "right": True},
    ]
    t4_pure = [
        {"id": "p_cut", "cls": "logic", "finish": "length", "tokens": [1, 2, 3], "right": False},
        {"id": "p_cf1", "cls": "logic", "finish": "stop", "tokens": [1, 2], "right": True},
        {"id": "p_cf2", "cls": "logic", "finish": "stop", "tokens": [1, 2], "right": True},
    ]
    f_base = _write_jsonl(tmp_path / "base.jsonl", base_rows)
    _write_jsonl(tmp_path / "t2_cut.jsonl", t2_cut)
    _write_jsonl(tmp_path / "t4_pure.jsonl", t4_pure)
    spec = _write_json(
        tmp_path / "spec.json",
        [
            {"label": "T2_cut", "T": 2, "path": "t2_cut.jsonl"},
            {"label": "T4_pure", "T": 4, "path": "t4_pure.jsonl"},
        ],
    )
    scores = _write_json(tmp_path / "scores.json", {})  # inline mode via empty dict
    out = tmp_path / "out.json"
    depth.scaling(f_base, spec, scores, out)
    r = report.read(out)
    assert r["monotonicity_flags"]["cutoff_only_gain_depths"] == ["T2_cut"]
    assert r["depth_scaling"]["depths"]["T2_cut"]["cutoff_resolved_gains"] == ["p_cut"]
    assert r["depth_scaling"]["depths"]["T2_cut"]["cutoff_free_net_gain"] == 0
    assert r["depth_scaling"]["depths"]["T4_pure"]["cutoff_free_net_gain"] == 1


def test_scaling_inline_mode_telemetry_and_relative_paths(tmp_path):
    sub = tmp_path / "nested"
    sub.mkdir()
    base_rows = [
        {"id": "p0", "cls": "arith", "finish": "stop", "tokens": [1, 2], "right": False},
        {"id": "p1", "cls": "arith", "finish": "stop", "tokens": [1, 2, 3], "right": True},
        {"id": "o0", "cls": "outside", "finish": "stop", "tokens": [9]},
    ]
    d1_rows = [
        {
            "id": "p0",
            "cls": "arith",
            "finish": "stop",
            "tokens": [1, 2],
            "right": True,
            "mean_T_executed": 2.0,
            "mean_T_on_fired": 3.0,
            "delta_by_t": {"1": 0.4, "2": 0.2},
            "flip_rate_by_t": {"1": 0.1, "2": 0.05},
        },
        {
            "id": "p1",
            "cls": "arith",
            "finish": "stop",
            "tokens": [1, 2],
            "right": True,
            "mean_T_executed": 4.0,
            "mean_T_on_fired": 5.0,
            "delta_by_t": {"1": 0.6, "2": 0.4},
            "flip_rate_by_t": {"1": 0.3, "2": 0.15},
        },
        {"id": "o0", "cls": "outside", "finish": "stop", "tokens": [9]},
    ]
    d2_rows = [
        {"id": "p0", "cls": "arith", "finish": "stop", "tokens": [1, 2], "right": True, "T_executed": 1.5},
        {"id": "p1", "cls": "arith", "finish": "stop", "tokens": [1, 2], "right": True, "T_executed": 2.5},
        {"id": "o0", "cls": "outside", "finish": "stop", "tokens": [9]},
    ]
    f_base = _write_jsonl(tmp_path / "base.jsonl", base_rows)
    _write_jsonl(sub / "d1.jsonl", d1_rows)
    _write_jsonl(sub / "d2.jsonl", d2_rows)
    spec = _write_json(
        sub / "spec.json",
        [
            {"label": "D1", "T": 2, "path": "d1.jsonl"},
            {"label": "D2", "T": 2.5, "path": "d2.jsonl"},
        ],
    )
    scores = _write_json(tmp_path / "inline.json", {"source": "inline"})
    out = tmp_path / "scaling_inline.json"
    depth.scaling(f_base, spec, scores, out)
    r = report.read(out)
    d1 = r["depth_scaling"]["depths"]["D1"]
    assert d1["T"] == 2
    assert d1["mean_T_executed"] == pytest.approx(3.0)
    assert d1["mean_T_on_fired"] == pytest.approx(4.0)
    assert d1["mean_delta_by_t"] == {"1": 0.5, "2": 0.3}
    assert d1["mean_flip_rate_by_t"] == {"1": 0.2, "2": 0.1}
    d2 = r["depth_scaling"]["depths"]["D2"]
    assert d2["T"] == pytest.approx(2.5)
    assert d2["mean_T_executed"] == pytest.approx(2.0)


def test_scaling_validation_errors(tmp_path):
    base_rows = [{"id": "p0", "cls": "logic", "finish": "stop", "tokens": [1], "right": True}]
    f_base = _write_jsonl(tmp_path / "base.jsonl", base_rows)
    f_d1 = _write_jsonl(tmp_path / "d1.jsonl", base_rows)
    f_scores = _write_json(tmp_path / "scores.json", {})

    # Duplicate labels
    spec_dup = _write_json(
        tmp_path / "spec_dup.json",
        [{"label": "T2", "T": 2, "path": str(f_d1)}, {"label": "T2", "T": 4, "path": str(f_d1)}],
    )
    with pytest.raises(SystemExit, match="duplicate depth label"):
        depth.scaling(f_base, spec_dup, f_scores, tmp_path / "r1.json")

    # Non-positive T
    spec_zero = _write_json(tmp_path / "spec_zero.json", [{"label": "T0", "T": 0, "path": str(f_d1)}])
    with pytest.raises(SystemExit, match="above the previous depth"):
        depth.scaling(f_base, spec_zero, f_scores, tmp_path / "r2.json")

    # Missing depth file
    spec_miss = _write_json(tmp_path / "spec_miss.json", [{"label": "T2", "T": 2, "path": "nope.jsonl"}])
    with pytest.raises(SystemExit, match="depth file not found"):
        depth.scaling(f_base, spec_miss, f_scores, tmp_path / "r3.json")

    # Non-finite telemetry (NaN in mean_T_executed and delta_by_t)
    d_nan = [{"id": "p0", "cls": "logic", "finish": "stop", "tokens": [1], "right": True, "mean_T_executed": float("nan")}]
    f_dnan = _write_jsonl(tmp_path / "dnan.jsonl", d_nan, allow_nan=True)
    spec_nan = _write_json(tmp_path / "spec_nan.json", [{"label": "T2", "T": 2, "path": str(f_dnan)}])
    with pytest.raises(SystemExit, match="non-finite 'mean_T_executed'"):
        depth.scaling(f_base, spec_nan, f_scores, tmp_path / "r4.json")

    d_map_nan = [{"id": "p0", "cls": "logic", "finish": "stop", "tokens": [1], "right": True, "delta_by_t": {"1": float("inf")}}]
    f_dmnan = _write_jsonl(tmp_path / "dmnan.jsonl", d_map_nan, allow_nan=True)
    spec_mnan = _write_json(tmp_path / "spec_mnan.json", [{"label": "T2", "T": 2, "path": str(f_dmnan)}])
    with pytest.raises(SystemExit, match="non-finite value in 'delta_by_t"):
        depth.scaling(f_base, spec_mnan, f_scores, tmp_path / "r5.json")

    # Unknown score ID
    spec_ok = _write_json(tmp_path / "spec_ok.json", [{"label": "T2", "T": 2, "path": str(f_d1)}])
    bad_scores = _write_json(
        tmp_path / "bad_scores.json",
        {"p0": {"cls": "logic", "base_right": True, "by_label": {"T2": True}}, "ghost": {"base_right": True, "by_label": {"T2": True}}},
    )
    with pytest.raises(SystemExit, match="score ids not found"):
        depth.scaling(f_base, spec_ok, bad_scores, tmp_path / "r6.json")


def test_scaling_cli_end_to_end(tmp_path):
    base_rows = [{"id": "p0", "cls": "logic", "finish": "stop", "tokens": [1, 2], "right": False}]
    d_rows = [{"id": "p0", "cls": "logic", "finish": "stop", "tokens": [1, 2], "right": True}]
    f_base = _write_jsonl(tmp_path / "base.jsonl", base_rows)
    _write_jsonl(tmp_path / "t2.jsonl", d_rows)
    spec = _write_json(tmp_path / "spec.json", [{"label": "T2", "T": 2, "path": "t2.jsonl"}])
    scores = _write_json(tmp_path / "scores.json", {})
    rep = tmp_path / "cli_scaling.json"
    proc = _run_cli("depth", "scaling", str(f_base), str(spec), str(scores), str(rep))
    assert proc.returncode == 0, proc.stderr
    assert "depth_scaling [T2 T=2]: 1/1 (+1/-0 net=+1" in proc.stdout
    assert report.read(rep)["depth_scaling"]["best_label"] == "T2"


# ---------------------------------------------------------------------------
# depth speculative
# ---------------------------------------------------------------------------


def test_speculative_pass_with_acceptance_rate_and_speedup(tmp_path):
    full1 = [
        {"id": "q0", "finish": "stop", "tokens": [1, 2, 3], "elapsed_sec": 2.0},
        {"id": "q1", "finish": "length", "tokens": [4, 5, 6, 7], "elapsed_sec": 4.0},
    ]
    full2 = [dict(r) for r in full1]
    spec_a = [
        {"id": "q0", "finish": "stop", "tokens": [1, 2, 3], "acceptance_rate": 0.75, "elapsed_sec": 1.0},
        {"id": "q1", "finish": "length", "tokens": [4, 5, 6, 7], "acceptance_rate": 0.85, "elapsed_sec": 2.0},
    ]
    out_a = tmp_path / "spec_a.json"
    depth.speculative(
        _write_jsonl(tmp_path / "a_f1.jsonl", full1),
        _write_jsonl(tmp_path / "a_f2.jsonl", full2),
        _write_jsonl(tmp_path / "a_sp.jsonl", spec_a),
        out_a,
    )
    ra = report.read(out_a)
    va = _verdict_by_code(ra)
    assert va == {"U0": (2, 2, True), "S1": (2, 2, True)}
    assert ra["depth_speculative"]["mismatches"] == 0
    assert ra["depth_speculative"]["mean_acceptance_rate"] == pytest.approx(0.8)
    assert ra["depth_speculative"]["speedup_vs_full"] == pytest.approx(2.0)

    # accepted_tokens / draft_tokens without elapsed_sec
    spec_b = [
        {"id": "q0", "finish": "stop", "tokens": [1, 2, 3], "accepted_tokens": 3, "draft_tokens": 4},
        {"id": "q1", "finish": "length", "tokens": [4, 5, 6, 7], "accepted_tokens": 5, "draft_tokens": 6},
    ]
    out_b = tmp_path / "spec_b.json"
    depth.speculative(
        _write_jsonl(tmp_path / "b_f1.jsonl", full1),
        _write_jsonl(tmp_path / "b_f2.jsonl", full2),
        _write_jsonl(tmp_path / "b_sp.jsonl", spec_b),
        out_b,
    )
    rb = report.read(out_b)
    assert rb["depth_speculative"]["mean_acceptance_rate"] == pytest.approx(0.8)
    assert rb["depth_speculative"]["speedup_vs_full"] is None


def test_speculative_fail_s1_token_and_finish_mismatch(tmp_path):
    full1 = [
        {"id": "q0", "finish": "stop", "tokens": [1, 2, 3]},
        {"id": "q1", "finish": "stop", "tokens": [4, 5, 6]},
        {"id": "q2", "finish": "stop", "tokens": [7, 8]},
    ]
    full2 = [dict(r) for r in full1]
    spec = [
        {"id": "q0", "finish": "stop", "tokens": [1, 99, 3]},  # token mismatch at index 1
        {"id": "q1", "finish": "length", "tokens": [4, 5, 6]},  # finish mismatch at index 3 (STOP)
        {"id": "q2", "finish": "stop", "tokens": [7, 8]},
    ]
    out = tmp_path / "spec_fail.json"
    with pytest.raises(SystemExit) as exc:
        depth.speculative(
            _write_jsonl(tmp_path / "f1.jsonl", full1),
            _write_jsonl(tmp_path / "f2.jsonl", full2),
            _write_jsonl(tmp_path / "sp.jsonl", spec),
            out,
        )
    assert exc.value.code == 1
    r = report.read(out)
    v = _verdict_by_code(r)
    assert v == {"U0": (3, 3, True), "S1": (1, 3, False)}
    assert r["depth_speculative"]["mismatches"] == 2
    by_id = {row["id"]: row for row in r["depth_rows"]}
    assert by_id["q0"]["first difference"] == 1
    assert "full_excerpt" not in by_id["q0"]  # decoded text depends on TOKENIZER: printed, not in the report
    assert by_id["q1"]["first difference"] == 3
    assert by_id["q2"]["first difference"] is None


def test_speculative_fail_u0_mismatch(tmp_path):
    full1 = [{"id": "q0", "finish": "stop", "tokens": [1, 2]}]
    full2 = [{"id": "q0", "finish": "stop", "tokens": [1, 9]}]
    spec = [{"id": "q0", "finish": "stop", "tokens": [1, 2]}]
    out = tmp_path / "spec_u0.json"
    with pytest.raises(SystemExit) as exc:
        depth.speculative(
            _write_jsonl(tmp_path / "f1.jsonl", full1),
            _write_jsonl(tmp_path / "f2.jsonl", full2),
            _write_jsonl(tmp_path / "sp.jsonl", spec),
            out,
        )
    assert exc.value.code == 1
    r = report.read(out)
    v = _verdict_by_code(r)
    assert v["U0"][2] is False
    assert v["S1"][2] is True


def test_speculative_validation_errors(tmp_path):
    full1 = [{"id": "q0", "finish": "stop", "tokens": [1, 2], "elapsed_sec": 1.0}]
    f1 = _write_jsonl(tmp_path / "f1.jsonl", full1)
    f2 = _write_jsonl(tmp_path / "f2.jsonl", full1)

    sp_nan = [{"id": "q0", "finish": "stop", "tokens": [1, 2], "acceptance_rate": float("nan")}]
    with pytest.raises(SystemExit, match=r"acceptance_rate on .* must be a number in \[0, 1\]"):
        depth.speculative(f1, f2, _write_jsonl(tmp_path / "sp_nan.jsonl", sp_nan, allow_nan=True), tmp_path / "r1.json")

    sp_neg_sec = [{"id": "q0", "finish": "stop", "tokens": [1, 2], "elapsed_sec": -0.5}]
    with pytest.raises(SystemExit, match="invalid elapsed_sec"):
        depth.speculative(f1, f2, _write_jsonl(tmp_path / "sp_neg.jsonl", sp_neg_sec), tmp_path / "r2.json")

    sp_neg_draft = [{"id": "q0", "finish": "stop", "tokens": [1, 2], "accepted_tokens": 1, "draft_tokens": -2}]
    with pytest.raises(SystemExit, match="must be integers with 0 <= accepted <= draft"):
        depth.speculative(f1, f2, _write_jsonl(tmp_path / "sp_draft.jsonl", sp_neg_draft), tmp_path / "r3.json")


def test_speculative_cli_end_to_end(tmp_path):
    full = [{"id": "q0", "finish": "stop", "tokens": [1, 2, 3], "elapsed_sec": 2.0}]
    sp_ok = [{"id": "q0", "finish": "stop", "tokens": [1, 2, 3], "acceptance_rate": 0.9, "elapsed_sec": 1.0}]
    sp_bad = [{"id": "q0", "finish": "stop", "tokens": [1, 2, 9], "acceptance_rate": 0.9, "elapsed_sec": 1.0}]
    f1 = _write_jsonl(tmp_path / "f1.jsonl", full)
    f2 = _write_jsonl(tmp_path / "f2.jsonl", full)
    f_ok = _write_jsonl(tmp_path / "sp_ok.jsonl", sp_ok)
    f_bad = _write_jsonl(tmp_path / "sp_bad.jsonl", sp_bad)

    rep_ok = tmp_path / "spec_ok.json"
    p_ok = _run_cli("depth", "speculative", str(f1), str(f2), str(f_ok), "none", str(rep_ok))
    assert p_ok.returncode == 0, p_ok.stderr
    assert "S1" in p_ok.stdout and "1 of 1 PASS" in p_ok.stdout

    rep_bad = tmp_path / "spec_bad.json"
    p_bad = _run_cli("depth", "speculative", str(f1), str(f2), str(f_bad), "none", str(rep_bad))
    assert p_bad.returncode == 1
    assert "S1" in p_bad.stdout and "0 of 1 FAIL" in p_bad.stdout


# ---------------------------------------------------------------------------
# Byte reproducibility, summary(), and CLI dispatch
# ---------------------------------------------------------------------------


def _assert_no_timestamp_keys(obj: object) -> None:
    forbidden = {"timestamp", "created_at", "date", "time", "datetime", "generated_at"}
    if isinstance(obj, dict):
        assert not (forbidden & {k.lower() for k in obj.keys()})
        for v in obj.values():
            _assert_no_timestamp_keys(v)
    elif isinstance(obj, list):
        for v in obj:
            _assert_no_timestamp_keys(v)


def test_depth_reports_byte_reproducible_and_timestamp_free(tmp_path):
    # bypass
    b1, b2, lp, outs = _sample_bypass_rows(with_logits=True)
    fb1 = _write_jsonl(tmp_path / "b1.jsonl", b1)
    fb2 = _write_jsonl(tmp_path / "b2.jsonl", b2)
    flp = _write_jsonl(tmp_path / "lp.jsonl", lp)
    fout = _write_json(tmp_path / "out.json", outs)
    bp1, bp2 = tmp_path / "bp1.json", tmp_path / "bp2.json"
    depth.bypass(fb1, fb2, flp, fout, bp1)
    depth.bypass(fb1, fb2, flp, fout, bp2)
    assert bp1.read_bytes() == bp2.read_bytes()
    _assert_no_timestamp_keys(report.read(bp1))

    # scaling
    s_base = _write_jsonl(tmp_path / "s_base.jsonl", [{"id": "p0", "cls": "logic", "finish": "stop", "tokens": [1], "right": False}])
    _write_jsonl(tmp_path / "s_t2.jsonl", [{"id": "p0", "cls": "logic", "finish": "stop", "tokens": [1], "right": True}])
    s_spec = _write_json(tmp_path / "s_spec.json", [{"label": "T2", "T": 2, "path": "s_t2.jsonl"}])
    s_scores = _write_json(tmp_path / "s_scores.json", {})
    sc1, sc2 = tmp_path / "sc1.json", tmp_path / "sc2.json"
    depth.scaling(s_base, s_spec, s_scores, sc1)
    depth.scaling(s_base, s_spec, s_scores, sc2)
    assert sc1.read_bytes() == sc2.read_bytes()
    _assert_no_timestamp_keys(report.read(sc1))

    # speculative
    sp1, sp2 = tmp_path / "sp1.json", tmp_path / "sp2.json"
    depth.speculative(fb1, fb2, fb1, sp1)
    depth.speculative(fb1, fb2, fb1, sp2)
    assert sp1.read_bytes() == sp2.read_bytes()
    _assert_no_timestamp_keys(report.read(sp1))


def test_summary_on_all_depth_reports_excludes_depth_rows(tmp_path):
    b1, b2, lp, outs = _sample_bypass_rows(with_logits=True)
    fb1 = _write_jsonl(tmp_path / "b1.jsonl", b1)
    fb2 = _write_jsonl(tmp_path / "b2.jsonl", b2)
    flp = _write_jsonl(tmp_path / "lp.jsonl", lp)
    fout = _write_json(tmp_path / "out.json", outs)
    bp = tmp_path / "bp.json"
    depth.bypass(fb1, fb2, flp, fout, bp)

    md_bp = report.summary(bp)
    assert "| PASS | U0 " in md_bp
    assert "| PASS | B1_logit " in md_bp
    assert "## depth_bypass" in md_bp
    assert "## Inputs" in md_bp
    assert "depth_rows" not in md_bp

    s_base = _write_jsonl(tmp_path / "s_base.jsonl", [{"id": "p0", "cls": "logic", "finish": "stop", "tokens": [1], "right": False}])
    _write_jsonl(tmp_path / "s_t2.jsonl", [{"id": "p0", "cls": "logic", "finish": "stop", "tokens": [1], "right": True}])
    s_spec = _write_json(tmp_path / "s_spec.json", [{"label": "T2", "T": 2, "path": "s_t2.jsonl"}])
    s_scores = _write_json(tmp_path / "s_scores.json", {})
    sc = tmp_path / "sc.json"
    depth.scaling(s_base, s_spec, s_scores, sc)

    md_sc = report.summary(sc)
    assert "## depth_scaling" in md_sc
    assert "## monotonicity_flags" in md_sc
    assert "depth_rows" not in md_sc

    sp = tmp_path / "sp.json"
    depth.speculative(fb1, fb2, fb1, sp)
    md_sp = report.summary(sp)
    assert "| PASS | S1 " in md_sp
    assert "## depth_speculative" in md_sp
    assert "depth_rows" not in md_sp

    # CLI summary check
    proc = _run_cli("summary", str(bp))
    assert proc.returncode == 0, proc.stderr
    assert "## depth_bypass" in proc.stdout
    assert "depth_rows" not in proc.stdout


def test_cli_depth_usage_and_unknown_subcommand():
    p_usage = _run_cli()
    assert p_usage.returncode != 0
    for phrase in ("depth bypass", "depth scaling", "depth speculative"):
        assert phrase in p_usage.stderr

    p_bad = _run_cli("depth", "bogus")
    assert p_bad.returncode != 0
    assert "depth bypass" in p_bad.stderr


def test_bypass_and_scaling_accept_integer_prompt_ids(tmp_path):
    rows = [{"id": 0, "finish": "stop", "tokens": [1, 2], "events": [], "right": False},
            {"id": 1, "finish": "stop", "tokens": [3], "events": [], "right": True}]
    f = _write_jsonl(tmp_path / "o.jsonl", rows)
    depth.bypass(f, f, f, _write_json(tmp_path / "out.json", [0]), tmp_path / "bp.json")
    assert _verdict_by_code(report.read(tmp_path / "bp.json"))["B1"] == (1, 1, True)

    spec = _write_json(tmp_path / "spec.json", [{"label": "T2", "T": 2, "path": "o.jsonl"}])
    scores = _write_json(tmp_path / "scores.json", {"0": {"base_right": False, "by_label": {"T2": True}},
                                                    "1": {"base_right": True, "by_label": {"T2": True}}})
    depth.scaling(f, spec, scores, tmp_path / "sc.json")
    assert report.read(tmp_path / "sc.json")["depth_scaling"]["depths"]["T2"]["gained_ids"] == [0]


def test_scaling_reads_depth_files_beside_the_spec_not_the_cwd(tmp_path, monkeypatch):
    row = {"id": "p0", "cls": "c", "finish": "stop", "tokens": [1], "right": False}
    (tmp_path / "s").mkdir()
    f_base = _write_jsonl(tmp_path / "s" / "base.jsonl", [row])
    _write_jsonl(tmp_path / "s" / "t2.jsonl", [dict(row, right=True)])
    _write_jsonl(tmp_path / "t2.jsonl", [row])  # a different file of the same name in the current folder
    spec = _write_json(tmp_path / "s" / "spec.json", [{"label": "T2", "T": 2, "path": "t2.jsonl"}])
    monkeypatch.chdir(tmp_path)
    depth.scaling(f_base, spec, _write_json(tmp_path / "scores.json", {}), tmp_path / "r.json")
    assert report.read(tmp_path / "r.json")["depth_scaling"]["depths"]["T2"]["right"] == 1


def test_scaling_requires_increasing_T_and_keeps_class_delta_unrounded(tmp_path):
    base = [{"id": f"p{i}", "cls": "c", "finish": "stop", "tokens": [1], "right": i == 0} for i in range(3)]
    f_base = _write_jsonl(tmp_path / "base.jsonl", base)
    _write_jsonl(tmp_path / "d.jsonl", [dict(r, right=i < 2) for i, r in enumerate(base)])
    scores = _write_json(tmp_path / "scores.json", {})
    for name, ts in (("down", [8, 2]), ("same", [2, 2]), ("one", [1])):
        spec = _write_json(tmp_path / f"{name}.json", [{"label": f"L{i}", "T": t, "path": "d.jsonl"} for i, t in enumerate(ts)])
        with pytest.raises(SystemExit, match="above the previous depth"):
            depth.scaling(f_base, spec, scores, tmp_path / "r.json")
    spec = _write_json(tmp_path / "ok.json", [{"label": "T2", "T": 2, "path": "d.jsonl"}])
    depth.scaling(f_base, spec, scores, tmp_path / "r.json")
    d = report.read(tmp_path / "r.json")["depth_scaling"]["depths"]["T2"]
    assert d["by_class"]["c"]["delta_acc_vs_base"] == d["delta_acc_vs_base"] == 0.3333


def test_speculative_rejects_bad_or_mixed_acceptance_fields(tmp_path):
    full = _write_jsonl(tmp_path / "f.jsonl", [{"id": "q0", "finish": "stop", "tokens": [1]}, {"id": "q1", "finish": "stop", "tokens": [2]}])
    cases = {
        "over": ([{"accepted_tokens": 5, "draft_tokens": 4}, {}], "0 <= accepted <= draft"),
        "float": ([{"accepted_tokens": 1.5, "draft_tokens": 4}, {}], "0 <= accepted <= draft"),
        "rate": ([{"acceptance_rate": 1.2}, {}], r"in \[0, 1\]"),
        "mixed": ([{"acceptance_rate": 1.0}, {"accepted_tokens": 0, "draft_tokens": 100}], "rows mix"),
    }
    for name, (extra, msg) in cases.items():
        sp = _write_jsonl(tmp_path / f"{name}.jsonl", [dict({"id": f"q{i}", "finish": "stop", "tokens": [i + 1]}, **e) for i, e in enumerate(extra)])
        with pytest.raises(SystemExit, match=msg):
            depth.speculative(full, full, sp, tmp_path / "r.json")


def test_scaling_cutoff_resolved_gains_needs_the_depth_output_to_stop(tmp_path):
    base = [{"id": "p0", "cls": "c", "finish": "length", "tokens": [1], "right": False}]
    f_base = _write_jsonl(tmp_path / "base.jsonl", base)
    _write_jsonl(tmp_path / "cut.jsonl", [dict(base[0], right=True)])
    _write_jsonl(tmp_path / "stop.jsonl", [dict(base[0], right=True, finish="stop")])
    spec = _write_json(tmp_path / "spec.json", [{"label": "T2", "T": 2, "path": "cut.jsonl"}, {"label": "T4", "T": 4, "path": "stop.jsonl"}])
    depth.scaling(f_base, spec, _write_json(tmp_path / "scores.json", {}), tmp_path / "r.json")
    d = report.read(tmp_path / "r.json")["depth_scaling"]["depths"]
    assert (d["T2"]["cutoff_resolved_gains"], d["T4"]["cutoff_resolved_gains"]) == ([], ["p0"])
