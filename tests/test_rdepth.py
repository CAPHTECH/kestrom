"""Unit and CLI tests for Pillar A `kestrom rdepth` and `kestrom generate --rdepth` coexistence.

All core tests run pure-Python + NumPy (CI-safe with zero MLX/model download dependency).
Runtime `decode_rdepth` coexistence tests use a tiny synthetic Gemma-4-shaped model and skip
automatically if `mlx.core` is unavailable.
"""
from __future__ import annotations

import io
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from kestrom import kv, rdepth, rules

REPO_ROOT = Path(__file__).resolve().parents[1]
EDIT_DIR = REPO_ROOT / "edit"
VERIFY_DIR = REPO_ROOT / "verify"


def _run_kestrom_cli(*args: str) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    paths = [str(EDIT_DIR), str(VERIFY_DIR)]
    existing = env.get("PYTHONPATH", "")
    if existing:
        paths.append(existing)
    env["PYTHONPATH"] = os.pathsep.join(paths)
    return subprocess.run(
        [sys.executable, "-m", "kestrom", *args],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def _dummy_kv_shared_model(
    num_layers: int = 42,
    num_shared: int = 18,
    previous_kvs: list[int] | None = None,
    hidden_size: int = 16,
    wrapped: bool = True,
    n_actual_layers: int | None = None,
):
    first_shared = num_layers - num_shared
    if previous_kvs is None and num_shared > 0:
        previous_kvs = list(range(first_shared)) + [
            max(0, first_shared - 2 + (i % 2)) for i in range(num_shared)
        ]
    args = SimpleNamespace(
        model_type="gemma4_text",
        num_hidden_layers=num_layers,
        num_kv_shared_layers=num_shared,
        hidden_size=hidden_size,
    )
    actual_n = num_layers if n_actual_layers is None else n_actual_layers
    inner = SimpleNamespace(
        args=args,
        layers=[object() for _ in range(actual_n)],
        previous_kvs=previous_kvs,
    )
    lm = SimpleNamespace(model=inner, args=args)
    return SimpleNamespace(language_model=lm) if wrapped else lm


def _make_fake_model_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text(json.dumps({"model_type": "gemma4_text"}), encoding="utf-8")
    (path / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "Dummy"}), encoding="utf-8")
    (path / "tokenizer.json").write_text(json.dumps({"version": "1.0"}), encoding="utf-8")
    # Valid minimal safetensors file (8-byte header length + padded JSON header + raw float32 bytes)
    blob = np.arange(16, dtype=np.float32).tobytes()
    hdr = json.dumps({"w": {"dtype": "F32", "shape": [4, 4], "data_offsets": [0, len(blob)]}}).encode("utf-8")
    hdr += b" " * (-len(hdr) % 8)
    (path / "model.safetensors").write_bytes(len(hdr).to_bytes(8, "little") + hdr + blob)
    return path


def _synthetic_aligned_pair(n: int = 64, d: int = 8, scale: float = 1.5, seed: int = 7):
    rng = np.random.default_rng(seed)
    # Random orthogonal matrix far from identity (negated QR)
    q, _ = np.linalg.qr(rng.standard_normal((d, d)))
    R_true = -q
    h_out = rng.standard_normal((n, d)).astype(np.float64)
    noise = 0.02 * rng.standard_normal((n, d))
    h_in = scale * (h_out @ R_true) + noise
    return h_out, h_in, R_true


# ---------------------------------------------------------------------------
# 1. KV-shared band auto-detection and refusal
# ---------------------------------------------------------------------------


def test_detect_kv_shared_band_gemma4_auto_and_manual():
    model = _dummy_kv_shared_model(num_layers=42, num_shared=18, hidden_size=2560, wrapped=True)
    info = rdepth.detect_kv_shared_band(model)
    assert info["supported"] is True
    assert info["num_hidden_layers"] == 42
    assert info["num_kv_shared_layers"] == 18
    assert info["first_shared_layer"] == 24
    assert info["layer_start"] == 24
    assert info["layer_end"] == 35
    assert info["num_layers_looped"] == 12
    assert info["readout_layers"] == 6
    assert info["hidden_size"] == 2560

    # Manual override inside read-only shared band [24..41]
    manual = rdepth.detect_kv_shared_band(model, layer_start=26, layer_end=38)
    assert manual["layer_start"] == 26
    assert manual["layer_end"] == 38
    assert manual["num_layers_looped"] == 13
    assert manual["readout_layers"] == 3

    # Unwrapped language_model (model.model)
    flat = _dummy_kv_shared_model(num_layers=42, num_shared=18, wrapped=False)
    assert rdepth.detect_kv_shared_band(flat)["layer_start"] == 24


def test_detect_kv_shared_band_refuses_unsupported_and_invalid_ranges():
    # num_kv_shared_layers == 0 (standard MHA/GQA or Qwen 3.5 hybrid)
    m_zero = _dummy_kv_shared_model(num_layers=32, num_shared=0)
    with pytest.raises(SystemExit, match="num_kv_shared_layers == 0"):
        rdepth.detect_kv_shared_band(m_zero)

    # Missing previous_kvs
    m_no_prev = _dummy_kv_shared_model(num_layers=42, num_shared=18, previous_kvs=None)
    m_no_prev.language_model.model.previous_kvs = None
    with pytest.raises(SystemExit, match="missing previous_kvs"):
        rdepth.detect_kv_shared_band(m_no_prev)

    # previous_kvs references a layer inside the shared band (>= first_shared): NOT read-only
    bad_prev = list(range(24)) + [23] * 17 + [24]
    m_bad_prev = _dummy_kv_shared_model(num_layers=42, num_shared=18, previous_kvs=bad_prev)
    with pytest.raises(SystemExit, match="not strictly read-only"):
        rdepth.detect_kv_shared_band(m_bad_prev)

    # Manual range outside [first_shared .. num_hidden_layers - 1]
    m_ok = _dummy_kv_shared_model(num_layers=42, num_shared=18)
    with pytest.raises(SystemExit, match="outside read-only KV-shared range"):
        rdepth.detect_kv_shared_band(m_ok, layer_start=23, layer_end=35)
    with pytest.raises(SystemExit, match="outside read-only KV-shared range"):
        rdepth.detect_kv_shared_band(m_ok, layer_start=24, layer_end=42)

    # layer_end < layer_start
    with pytest.raises(SystemExit, match="layer_end < layer_start"):
        rdepth.detect_kv_shared_band(m_ok, layer_start=30, layer_end=28)

    # Small shared config where auto readout leaves auto_lb < auto_la (L=10, S=2 -> first_shared=8, readout=2 -> lb=7 < 8)
    m_tiny_shared = _dummy_kv_shared_model(num_layers=10, num_shared=2)
    with pytest.raises(SystemExit, match="layer_end < layer_start"):
        rdepth.detect_kv_shared_band(m_tiny_shared)

    # Config/layer count mismatch
    m_mismatch = _dummy_kv_shared_model(num_layers=42, num_shared=18, n_actual_layers=40)
    with pytest.raises(SystemExit, match="config num_hidden_layers"):
        rdepth.detect_kv_shared_band(m_mismatch)


# ---------------------------------------------------------------------------
# 2. Closed-form solver, calibration corpus, .npz safety & SHA-256 fingerprint
# ---------------------------------------------------------------------------


def test_solve_feedback_matrix_procrustes_ridge_and_guards():
    h_out, h_in, R_true = _synthetic_aligned_pair(n=80, d=8, scale=1.75)

    R_proc, st_proc = rdepth.solve_feedback_matrix(h_out, h_in, method="procrustes", val_ratio=0.15)
    assert R_proc.dtype == np.float32
    assert R_proc.shape == (8, 8)
    assert st_proc["method"] == "procrustes"
    assert st_proc["val_cos_aligned"] > st_proc["val_cos_raw"]
    assert st_proc["val_cos_aligned"] > 0.99
    assert st_proc["orthogonality_max_err"] < 1e-5
    assert st_proc["scale"] == pytest.approx(1.75, rel=0.05)
    assert np.allclose(R_proc, R_true, atol=0.05)

    R_ridge, st_ridge = rdepth.solve_feedback_matrix(h_out, h_in, method="ridge", val_ratio=0.15, ridge_lambda=1e-2)
    assert R_ridge.dtype == np.float32
    assert st_ridge["method"] == "ridge"
    assert st_ridge["val_cos_aligned"] > st_ridge["val_cos_raw"]

    # Quality guard: identical inputs (val_cos_raw == 1.0 -> val_cos_aligned <= val_cos_raw) must refuse
    with pytest.raises(SystemExit, match="quality guard failed"):
        rdepth.solve_feedback_matrix(h_out, h_out, method="procrustes")

    # Non-finite input rejected
    h_bad = h_out.copy()
    h_bad[0, 0] = float("nan")
    with pytest.raises(SystemExit, match="non-finite"):
        rdepth.solve_feedback_matrix(h_bad, h_in)

    # Too few tokens rejected
    with pytest.raises(SystemExit, match="insufficient calibration tokens"):
        rdepth.solve_feedback_matrix(h_out[:4], h_in[:4])

    # Invalid val_ratio / method rejected
    with pytest.raises(SystemExit, match="val_ratio"):
        rdepth.solve_feedback_matrix(h_out, h_in, val_ratio=0.5)
    with pytest.raises(SystemExit, match="method"):
        rdepth.solve_feedback_matrix(h_out, h_in, method="lora")


def test_solve_feedback_matrix_fits_unit_rows_and_scale_restores_magnitude():
    rng = np.random.default_rng(3)
    d = 8
    q_true, _ = np.linalg.qr(rng.normal(size=(d, d)))
    q_sink, _ = np.linalg.qr(rng.normal(size=(d, d)))
    h_out = rng.normal(size=(200, d))
    h_in = 3.0 * h_out @ q_true
    h_in[::25] = 100.0 * h_out[::25] @ q_sink  # a few high-norm rows that follow another map
    R, st = rdepth.solve_feedback_matrix(h_out, h_in, method="procrustes")
    ordinary = [i for i in range(170) if i % 25]
    cos = np.sum((h_out[ordinary] @ R) * h_in[ordinary], -1) / np.linalg.norm(h_out[ordinary] @ R, axis=-1) / np.linalg.norm(h_in[ordinary], axis=-1)
    assert np.mean(cos) > 0.85  # the unit-row fit follows the ordinary rows, not the high-norm ones
    for method, lam in (("procrustes", 10.0), ("ridge", 1e-6)):
        x_out = rng.normal(size=(120, d))
        R, st = rdepth.solve_feedback_matrix(x_out, 3.0 * x_out @ q_true, method=method, ridge_lambda=lam)
        ratio = st["scale"] * np.linalg.norm(x_out @ R, axis=-1) / np.linalg.norm(3.0 * x_out @ q_true, axis=-1)
        assert np.median(ratio) == pytest.approx(1.0, abs=0.02), method  # the norm ratio is applied once


def test_load_calibration_texts_bundled_and_custom(tmp_path):
    texts, sha1 = rdepth.load_calibration_texts()
    texts2, sha2 = rdepth.load_calibration_texts()
    assert len(texts) == 48
    assert all(isinstance(t, str) and len(t.strip()) > 20 for t in texts)
    assert sha1 == sha2 and len(sha1) == 64

    custom = tmp_path / "cal.json"
    custom.write_text(json.dumps(["Paragraph one.", "Paragraph two."]), encoding="utf-8")
    ct, csha = rdepth.load_calibration_texts(custom)
    assert ct == ["Paragraph one.", "Paragraph two."]
    assert len(csha) == 64

    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps([]), encoding="utf-8")
    with pytest.raises(SystemExit, match="non-empty JSON list"):
        rdepth.load_calibration_texts(bad)


def test_save_load_map_allow_pickle_false_and_1byte_safetensors_tamper(tmp_path):
    model_dir = _make_fake_model_dir(tmp_path / "model")
    model = _dummy_kv_shared_model(num_layers=42, num_shared=18, hidden_size=8)
    h_out, h_in, _ = _synthetic_aligned_pair(n=64, d=8, scale=1.25)
    mat, stats = rdepth.solve_feedback_matrix(h_out, h_in)

    meta = {
        "format": rdepth.FORMAT,
        "model_fingerprint": kv.model_fingerprint(model_dir),
        "arch": {
            "model_type": "gemma4_text",
            "num_hidden_layers": 42,
            "num_kv_shared_layers": 18,
            "first_shared_layer": 24,
            "readout_layers": 6,
        },
        "layer_start": 24,
        "layer_end": 35,
        "hidden_size": 8,
        "method": "procrustes",
        "scale": stats["scale"],
        "val_cos_raw": stats["val_cos_raw"],
        "val_cos_aligned": stats["val_cos_aligned"],
        "orthogonality_max_err": stats["orthogonality_max_err"],
    }
    npz_path = tmp_path / "map.npz"
    rdepth.save_map(npz_path, mat, meta)

    # Valid load with model_dir and model passes
    loaded_mat, loaded_meta = rdepth.load_map(npz_path, model_dir=model_dir, model=model)
    assert np.array_equal(loaded_mat, mat)
    assert loaded_meta["format"] == "kestrom-rdepth-v1"

    # inspect_model_and_map reports PASS
    info, ok = rdepth.inspect_model_and_map(model_dir, model, npz_path)
    assert ok is True
    assert info["supported"] is True
    assert info["map_valid"] is True
    assert info["map"]["fingerprint_match"] is True
    assert info["map"]["orthogonality_max_err"] < 1e-5

    # Reject pickled object array in .npz (`allow_pickle=False`)
    pickled_npz = tmp_path / "pickled.npz"
    np.savez(str(pickled_npz), matrix=mat, meta=np.array({"format": rdepth.FORMAT}, dtype=object))
    with pytest.raises(SystemExit, match="allow_pickle=False"):
        rdepth.load_map(pickled_npz)

    # Same-size 1-byte tamper inside model.safetensors MUST be rejected by SHA-256 fingerprint
    st_file = model_dir / "model.safetensors"
    orig_bytes = bytearray(st_file.read_bytes())
    orig_size = len(orig_bytes)
    orig_bytes[-1] ^= 0x01
    st_file.write_bytes(bytes(orig_bytes))
    assert st_file.stat().st_size == orig_size

    with pytest.raises(SystemExit, match="model fingerprint mismatch"):
        rdepth.load_map(npz_path, model_dir=model_dir, model=model)

    info_bad, ok_bad = rdepth.inspect_model_and_map(model_dir, model, npz_path)
    assert ok_bad is False
    assert info_bad["map_valid"] is False
    assert "model fingerprint mismatch" in info_bad["map_error"]

    # Unsupported model in inspect_model_and_map returns (supported=False, False)
    bad_model = _dummy_kv_shared_model(num_layers=32, num_shared=0)
    info_unsup, ok_unsup = rdepth.inspect_model_and_map(model_dir, bad_model)
    assert ok_unsup is False
    assert info_unsup["supported"] is False


def test_inspect_refuses_non_orthogonal_procrustes_and_load_map_refuses_bad_meta(tmp_path):
    model_dir = _make_fake_model_dir(tmp_path / "model")
    model = _dummy_kv_shared_model(num_layers=42, num_shared=18, hidden_size=4)
    meta = {"format": rdepth.FORMAT, "model_fingerprint": kv.model_fingerprint(model_dir), "layer_start": 24, "layer_end": 35,
            "hidden_size": 4, "method": "procrustes", "scale": 1.0}
    stretched = tmp_path / "stretched.npz"
    rdepth.save_map(stretched, np.diag([5.0, 0.1, 1.0, 1.0]), meta)
    info, ok = rdepth.inspect_model_and_map(model_dir, model, stretched)
    assert ok is False and "not orthogonal" in info["map_error"]
    rdepth.save_map(stretched, np.diag([5.0, 0.1, 1.0, 1.0]), dict(meta, method="ridge"))
    assert rdepth.inspect_model_and_map(model_dir, model, stretched)[1] is True  # ridge maps are not orthogonal

    for name, raw in (("badjson", "{not json"), ("list", json.dumps([rdepth.FORMAT])),
                      ("noband", json.dumps({k: v for k, v in meta.items() if k != "layer_start"}))):
        bad = tmp_path / f"{name}.npz"
        np.savez(str(bad), matrix=np.eye(4, dtype=np.float32), meta=np.array(raw))
        with pytest.raises(SystemExit, match="rdepth: "):
            rdepth.load_map(bad, model=model)


# ---------------------------------------------------------------------------
# 3. Stage-1 Hard Gate (including Gemma 4 closed empty thought block exclusion)
# ---------------------------------------------------------------------------


def test_stage1_gate_outside_zero_fire_and_gemma4_empty_thought_exclusion():
    # Gemma 4 enable_thinking=False appends closed empty `<|channel>thought\n<channel|>`
    gemma4_outside = (
        "<|turn>user\nWhat is the capital of Portugal?<turn|>\n"
        "<|turn>model\n<|channel>thought\n<channel|>"
    )
    assert rdepth.has_unclosed_think_prompt(gemma4_outside) is False
    assert rdepth.stage1_prompt_active(gemma4_outside, gate="auto") is False
    assert rdepth.stage1_prompt_active(gemma4_outside, gate="thinking") is False
    assert rdepth.stage1_prompt_active(gemma4_outside, gate="always") is True

    # Other closed/outside prompts must also stay inactive
    for outside_prompt in (
        "What is the boiling point of water in Celsius?",
        "Compute 17 + 28.",
        "<|turn>user\nTranslate hello into Japanese.<turn|>\n<|turn>model\n<|channel>thought\n<channel|>",
        "<|im_start|>user\nCapital of Japan?<|im_end|>\n<|im_start|>assistant\n<think>\n</think>",
        # Numbered list in system prompt only (user turn is simple factual) must not false-fire
        "<|turn>system\n1. Be concise.\n2. Be polite.<turn|>\n"
        "<|turn>user\nWhat color is the sky?<turn|>\n<|turn>model\n<|channel>thought\n<channel|>",
    ):
        assert rdepth.stage1_prompt_active(outside_prompt, gate="auto") is False, outside_prompt
        assert rdepth.stage1_prompt_active(outside_prompt, gate="thinking") is False, outside_prompt


def test_stage1_gate_fires_on_multistep_paren_expr_and_unclosed_think():
    multistep = (
        "<|turn>user\nFollow these steps:\n1. Start with x = 5.\n2. Multiply x by 3.<turn|>\n"
        "<|turn>model\n<|channel>thought\n<channel|>"
    )
    assert rdepth.stage1_prompt_active(multistep, gate="auto") is True

    paren_expr = "<|turn>user\nEvaluate (14 + 9) * 3.<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"
    assert rdepth.stage1_prompt_active(paren_expr, gate="auto") is True

    paren_rhs = "Compute 100 - (12 + 7)."
    assert rdepth.stage1_prompt_active(paren_rhs, gate="auto") is True

    unclosed_gemma = "<|turn>user\nSolve carefully.<turn|>\n<|turn>model\n<|channel>thought\n"
    assert rdepth.has_unclosed_think_prompt(unclosed_gemma) is True
    assert rdepth.stage1_prompt_active(unclosed_gemma, gate="auto") is True
    assert rdepth.stage1_prompt_active(unclosed_gemma, gate="thinking") is True

    unclosed_think = "<|im_start|>user\nSolve carefully.<|im_end|>\n<|im_start|>assistant\n<think>\n"
    assert rdepth.has_unclosed_think_prompt(unclosed_think) is True
    assert rdepth.stage1_prompt_active(unclosed_think, gate="auto") is True

    with pytest.raises(SystemExit, match="--rdepth-gate"):
        rdepth.stage1_prompt_active("hello", gate="bogus")


# ---------------------------------------------------------------------------
# 4. Option validation, saturation warning, and rules coexistence checks
# ---------------------------------------------------------------------------


def test_validate_rdepth_options_saturation_warning_and_cap():
    # Default T=2: no warning
    buf = io.StringIO()
    rdepth.validate_rdepth_options(loops=2, stderr=buf)
    assert buf.getvalue() == ""

    # T=3 and T=4: accepted with stderr saturation warning
    for t in (3, 4):
        buf = io.StringIO()
        rdepth.validate_rdepth_options(loops=t, stderr=buf)
        assert "WARNING:" in buf.getvalue()
        assert "saturates at T=2" in buf.getvalue()

    # T>4 and T<1 rejected
    for bad_t in (0, -1, 5, 8, True):
        with pytest.raises(SystemExit, match="--rdepth-loops"):
            rdepth.validate_rdepth_options(loops=bad_t)

    # Invalid mode / gate / tau / alpha / beta
    with pytest.raises(SystemExit, match="--rdepth-mode"):
        rdepth.validate_rdepth_options(mode="momentum")
    with pytest.raises(SystemExit, match="--rdepth-gate"):
        rdepth.validate_rdepth_options(gate="never")
    with pytest.raises(SystemExit, match="--rdepth-tau"):
        rdepth.validate_rdepth_options(tau=1.2)
    with pytest.raises(SystemExit, match="--rdepth-alpha"):
        rdepth.validate_rdepth_options(alpha=0.0)
    with pytest.raises(SystemExit, match="--rdepth-beta"):
        rdepth.validate_rdepth_options(beta=-0.1)


def test_check_rules_compatibility_allows_safe_and_refuses_attach_rules():
    # Safe combinations: empty, kv:, alu:, open:, phrase:, loopguard:
    rdepth.check_rules_compatibility({})
    rdepth.check_rules_compatibility(
        {
            "adds": [],
            "tokens": None,
            "moves": [],
            "bans": [],
            "used": [],
            "kv": ("bank", 3),
            "alu": 4,
            "open": ("A",),
            "phrases": ("bad",),
            "window": 64,
        }
    )

    # Real compiled safe DSL (alu + phrase + loopguard) shaped like `rules.load()` passes
    safe_compiled = rules.compile_rules('alu: 4\nphrase: "never say this"\nloopguard: 64\n', None)
    safe_loaded_like = dict(safe_compiled, tokens=safe_compiled["tokens"] or None)
    rdepth.check_rules_compatibility(safe_loaded_like)

    # Forbidden rules (add, out, move, ban, logit-rule) must raise SystemExit
    for key, val, expected_word in (
        ("adds", [("dummy",)], "add"),
        ("tokens", [1, 2], "out"),
        ("moves", [("dummy",)], "move"),
        ("bans", [("dummy",)], "ban"),
        ("used", ["u1"], "logit-rule"),
    ):
        with pytest.raises(SystemExit, match=expected_word):
            rdepth.check_rules_compatibility({key: val})

    # Real compiled `out` rule via rules.compile_rules is rejected
    out_side = rules.compile_rules('in a: match "x"\nh1 u: any(a)\nh2 v: any(u)\nout tok: 1*v\n', None)
    with pytest.raises(SystemExit, match="v1 does not support"):
        rdepth.check_rules_compatibility(out_side)


# ---------------------------------------------------------------------------
# 5. CLI registration and help text
# ---------------------------------------------------------------------------


def test_cli_registration_and_help():
    p_top = _run_kestrom_cli()
    assert p_top.returncode != 0
    assert "Experimental commands" in p_top.stderr
    assert "rdepth {fit, inspect}" in p_top.stderr

    p_rdepth = _run_kestrom_cli("rdepth")
    assert p_rdepth.returncode != 0
    assert "kestrom rdepth fit" in p_rdepth.stderr
    assert "kestrom rdepth inspect" in p_rdepth.stderr

    p_gen = _run_kestrom_cli("generate", "--help")
    # kestrom_verify.call() prints module docstring to stderr and exits 1 on --help
    help_text = p_gen.stdout + p_gen.stderr
    for flag in ("--rdepth", "--rdepth-mode", "--rdepth-loops", "--rdepth-tau", "--rdepth-alpha", "--rdepth-beta", "--rdepth-gate"):
        assert flag in help_text


# ---------------------------------------------------------------------------
# 6. Runtime `decode_rdepth` coexistence tests (synthetic tiny model, MLX-only)
# ---------------------------------------------------------------------------


def _build_synthetic_mlx_gemma4(mx, vocab_chars: str, step_plan: list[dict]):
    """Build a tiny 6-layer Gemma-4-shaped MLX model (layers 0..2 KV, 3..5 shared; band [3..3]).

    `step_plan[step_idx]` is a dict with:
      - `t1`: logits list of len(vocab) for pass t=1 (and unmodified model())
      - `t2`: optional logits list of len(vocab) when pass t>=2 runs (default same as t1)
    """
    V = len(vocab_chars)
    D = 4

    class DummyCache:
        def __init__(self):
            self.offset = 0
            self.state = [mx.zeros((1,))]

    class DummyLayer:
        def __init__(self, idx: int, parent):
            self.idx = idx
            self.parent = parent

        def __call__(self, h, mask, cache, per_layer_input=None, shared_kv=None, offset=None):
            if self.idx == 0 and cache is not None:
                cache.offset += int(h.shape[1])
                self.parent.current_step = max(0, cache.offset - self.parent.prompt_len)
            # Tag pass t>=2 via channel 0 > 0.5 (h_in_1 has channel 0 == 0.0; feedback sets channel 0 == 1.0)
            if self.idx == 3:
                self.parent.band_calls += 1
            return h, shared_kv, offset

    class DummyInner:
        def __init__(self, parent):
            self.parent = parent
            self.args = SimpleNamespace(
                model_type="gemma4_text",
                num_hidden_layers=6,
                num_kv_shared_layers=3,
                hidden_size=D,
            )
            self.layers = [DummyLayer(i, parent) for i in range(6)]
            self.previous_kvs = [0, 1, 2, 1, 2, 1]
            self.embed_scale = 1.0
            self.hidden_size_per_layer_input = 0

        def embed_tokens(self, tok_arr):
            # Pass t=1 starts with [0.0, 1.0, 0.0, 0.0] so h_out @ R maps channel 0 -> 1.0 on pass t=2
            bsz, seqlen = tok_arr.shape
            base = mx.array([0.0, 1.0, 0.0, 0.0], dtype=mx.float32)
            return mx.broadcast_to(base[None, None, :], (bsz, seqlen, D))

        def _make_masks(self, h, full_cache):
            return [None] * 6

        def norm(self, h):
            return h

    class DummyLM:
        def __init__(self, parent):
            self.parent = parent
            self.model = DummyInner(parent)
            self.args = self.model.args
            self.tie_word_embeddings = False
            self.final_logit_softcapping = None

        def lm_head(self, h):
            # Determine step index from cache offset (prompt length is subtracted by caller via step_base)
            step_idx = max(0, self.parent.current_step)
            plan = step_plan[min(step_idx, len(step_plan) - 1)]
            is_t2 = float(h[0, -1, 0].item()) > 0.1
            vec = plan.get("t2", plan["t1"]) if is_t2 else plan["t1"]
            if is_t2:
                self.parent.t2_head_calls += 1
            z = mx.array(vec, dtype=mx.float32)
            return mx.broadcast_to(z[None, None, :], (h.shape[0], h.shape[1], V))

    class DummyModel:
        def __init__(self):
            self.language_model = DummyLM(self)
            self.band_calls = 0
            self.t2_head_calls = 0
            self.direct_calls = 0
            self.current_step = 0
            self.prompt_len = 0

        def make_cache(self):
            return [DummyCache() for _ in range(3)]

        def __call__(self, tok_arr, cache=None):
            # Record original prompt_len once so restarts after rewind keep absolute output step indices
            if cache is not None and self.prompt_len == 0 and tok_arr.shape[1] >= 1:
                self.prompt_len = int(tok_arr.shape[1]) + 1
            if cache is not None:
                cache[0].offset += int(tok_arr.shape[1])
                self.current_step = max(0, cache[0].offset - self.prompt_len)
            self.direct_calls += 1
            plan = step_plan[min(self.current_step, len(step_plan) - 1)]
            z = mx.array(plan["t1"], dtype=mx.float32)
            return mx.broadcast_to(z[None, None, :], (tok_arr.shape[0], tok_arr.shape[1], V))

    return DummyModel()


class _CharTok:
    def __init__(self, chars: str, eos: str = "$"):
        self.CH = chars + eos
        self.eos_token_ids = {self.CH.index(eos)}

    def encode(self, s: str, add_special_tokens: bool = False) -> list[int]:
        return [self.CH.index(c) for c in s]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.CH[i] for i in ids)


def _logits_for(tok: _CharTok, top_ch: str, margin: float = 10.0) -> list[float]:
    z = [0.0] * len(tok.CH)
    z[tok.CH.index(top_ch)] = margin
    return z


def test_decode_rdepth_alu_skip_kv_step0_and_phrase_rewind_truncation(monkeypatch):
    mx = pytest.importorskip("mlx.core")
    pytest.importorskip("mlx_lm.models.cache")

    # Orthogonal matrix mapping channel 1 -> channel 0 so pass t=2 has h[0] > 0.1
    R = np.array(
        [
            [0.0, 1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    cfg = rdepth.RDepthConfig(
        matrix=R,
        meta={"format": rdepth.FORMAT},
        layer_start=3,
        layer_end=3,
        scale=1.0,
        mode="loopcd",
        loops=2,
        tau=0.98,
        alpha=0.5,
        beta=0.5,
        gate="always",
    )

    # --- Subtest A: ALU injection forces T=1 skip, while low-conf non-ALU step fires T=2 + kv step-0 ---
    tok_a = _CharTok("0123456789 +=x")
    # Model outputs "1000 + 2 =" (high conf, T=1), then 5 low-conf steps during which ALU injects " 1002",
    # then 1 low-conf step AFTER ALU finishes where rdepth MUST fire (t1="x", t2="9") -> chooses "9", then "$"
    prefix_str = "1000 + 2 ="
    plan_a = [{"t1": _logits_for(tok_a, ch, margin=20.0)} for ch in prefix_str]
    # 5 ALU-injected steps (indices 10..14): low confidence if rdepth ran, so ALU skip MUST bypass T=2
    for _ in range(5):
        plan_a.append({"t1": _logits_for(tok_a, "x", margin=0.2), "t2": _logits_for(tok_a, "0", margin=5.0)})
    # Step 15 (post-ALU): low confidence -> rdepth fires T=2 and flips "x" -> "9"
    plan_a.append({"t1": _logits_for(tok_a, "x", margin=0.2), "t2": _logits_for(tok_a, "9", margin=5.0)})
    # Step 16: high confidence EOS
    plan_a.append({"t1": _logits_for(tok_a, "$", margin=20.0)})

    model_a = _build_synthetic_mlx_gemma4(mx, "0123456789 +=x$", plan_a)
    kv_calls = []

    def cache_fn_a():
        kv_calls.append(1)
        return model_a.make_cache()

    alu_fires: list[dict] = []
    toks_a, finish_a, fired_a, _, meta_a = rdepth.decode_rdepth(
        model_a,
        tok_a,
        tok_a.encode("1+1"),  # len 3 > 2
        max_tokens=20,
        cfg=cfg,
        prompt_text="1+1",
        cache_fn=cache_fn_a,
        alu=4,
        alu_fires=alu_fires,
    )
    assert finish_a == "stop"
    assert tok_a.decode(toks_a) == "1000 + 2 = 10029"
    assert len(kv_calls) == 1
    assert 0 in fired_a  # kv: step-0 launch priority
    assert len(alu_fires) == 1 and alu_fires[0]["injected"] == "1002"
    # T=2 MUST NOT have executed during the 5 ALU injection steps (10..14); ONLY step 15 fired rdepth!
    assert model_a.t2_head_calls == 1
    assert meta_a["stage1_active"] is True
    assert meta_a["fired_steps"] == 1
    assert 15 in fired_a

    # --- Subtest B: Phrase rewind truncates stale rdepth events >= back ---
    tok_b = _CharTok("abcde")
    # Pass 1 emits: step 0 "a" (low-conf -> fires rdepth at 0), step 1 "b" (low-conf -> fires rdepth at 1),
    # step 2 "c" (low-conf -> fires rdepth at 2) -> matches banned phrase "bc" starting at pos 1 -> rewind back=1, ban "b"!
    # Pass 2 from pos 1: "b" is banned, model picks "d" (high-conf, T=1), then "$" (high-conf, T=1).
    z_step1 = [0.0] * len(tok_b.CH)
    z_step1[tok_b.CH.index("b")] = 0.5
    z_step1[tok_b.CH.index("d")] = 0.3
    plan_b = [
        {"t1": _logits_for(tok_b, "a", margin=0.2), "t2": _logits_for(tok_b, "a", margin=0.2)},
        {"t1": z_step1, "t2": z_step1},
        {"t1": _logits_for(tok_b, "c", margin=0.2), "t2": _logits_for(tok_b, "c", margin=0.2)},
        {"t1": _logits_for(tok_b, "$", margin=20.0)},
    ]
    model_b = _build_synthetic_mlx_gemma4(mx, "abcde$", plan_b)
    # On restart at pos 1, make step 1 high-confidence for "d" when "b" is banned? No, step 1 still has margin 0.3 on d,
    # wait: after rewind back=1, pos 2 is "$", NOT "c"! So event at pos 2 MUST be truncated and NOT in final fired!
    monkeypatch.setattr("mlx_lm.models.cache.make_prompt_cache", lambda m: m.make_cache())
    # Make step 2 emit EOS on pass 2 (after 1 rewind)
    orig_lm_head = model_b.language_model.lm_head
    restarts = {"n": 0}
    orig_make = model_b.make_cache

    def track_cache():
        restarts["n"] += 1
        return orig_make()

    model_b.make_cache = track_cache

    def patched_lm_head(h):
        if restarts["n"] >= 2 and model_b.current_step >= 2:
            z = mx.array(_logits_for(tok_b, "$", margin=20.0), dtype=mx.float32)
            return mx.broadcast_to(z[None, None, :], (h.shape[0], h.shape[1], len(tok_b.CH)))
        return orig_lm_head(h)

    model_b.language_model.lm_head = patched_lm_head

    toks_b, finish_b, fired_b, detail_b, meta_b = rdepth.decode_rdepth(
        model_b,
        tok_b,
        tok_b.encode("aaa"),
        max_tokens=10,
        cfg=cfg,
        prompt_text="aaa",
        phrases=("bc",),
    )
    assert finish_b == "stop"
    assert tok_b.decode(toks_b) == "ad"
    assert len(detail_b) == 1 and detail_b[0]["position"] == 1
    # Stale rdepth event at position 2 (before rewind back=1) MUST be truncated!
    assert 2 not in fired_b
    assert 0 in fired_b and 1 in fired_b
    assert meta_b["fired_steps"] == 2


def test_decode_rdepth_thinking_gate_dynamic_span_and_outside_bypass(monkeypatch):
    mx = pytest.importorskip("mlx.core")
    pytest.importorskip("mlx_lm.models.cache")

    class _WordTok:
        def __init__(self, vocab: list[str]):
            self.vocab = vocab
            self.eos_token_ids = {vocab.index("<eos>")}

        def encode(self, s: str, add_special_tokens: bool = False) -> list[int]:
            return [self.vocab.index(tok) for tok in s.split()]

        def decode(self, ids: list[int]) -> str:
            return "".join(self.vocab[i] for i in ids)

    vocab = ["<|turn>user\n", "Hi", "<turn|>\n<|turn>model\n", "<|channel>thought\n", "A", "B", "<channel|>", "C", "<eos>"]
    tok = _WordTok(vocab)

    def logits_w(word: str, margin: float = 10.0) -> list[float]:
        z = [0.0] * len(vocab)
        z[vocab.index(word)] = margin
        return z

    # Step 0: model emits "<|channel>thought\n" (low conf, NOT yet in thought -> T=1 unmodified model())
    # Step 1: inside thought span, low conf -> rdepth fires T=2 and flips "A" -> "B"!
    # Step 2: emits "<channel|>" (high conf -> T=1, closes thought span)
    # Step 3: post-thought answer token (low conf, thought closed -> T=1 unmodified model(), NO T=2!)
    # Step 4: "<eos>"
    plan = [
        {"t1": logits_w("<|channel>thought\n", margin=0.2), "t2": logits_w("A", margin=5.0)},
        {"t1": logits_w("A", margin=0.2), "t2": logits_w("B", margin=5.0)},
        {"t1": logits_w("<channel|>", margin=20.0)},
        {"t1": logits_w("C", margin=0.2), "t2": logits_w("A", margin=5.0)},
        {"t1": logits_w("<eos>", margin=20.0)},
    ]
    R = np.array(
        [[0.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
        dtype=np.float32,
    )
    cfg = rdepth.RDepthConfig(
        matrix=R,
        meta={"format": rdepth.FORMAT},
        layer_start=3,
        layer_end=3,
        scale=1.0,
        mode="loopcd",
        loops=2,
        tau=0.98,
        alpha=0.5,
        beta=0.5,
        gate="thinking",
    )
    model = _build_synthetic_mlx_gemma4(mx, "0" * len(vocab), plan)
    monkeypatch.setattr("mlx_lm.models.cache.make_prompt_cache", lambda m: m.make_cache())
    # The readout must use the model module's own (compiled) softcap, as model() does; this one records and keeps the logits.
    softcaps = []
    monkeypatch.setattr(sys.modules[type(model.language_model).__module__], "logit_softcap",
                        lambda cap, x: (softcaps.append(cap), x)[1], raising=False)
    model.language_model.final_logit_softcapping = 30.0

    ids = [0, 1, 2]
    prompt_text = tok.decode(ids)
    toks, finish, fired, _, meta = rdepth.decode_rdepth(model, tok, ids, max_tokens=10, cfg=cfg, prompt_text=prompt_text)
    assert softcaps and set(softcaps) == {30.0}
    assert finish == "stop"
    assert tok.decode(toks) == "<|channel>thought\nB<channel|>C"
    # Only step 1 (inside thought block) should have triggered T=2!
    assert fired == {1}
    assert model.t2_head_calls == 1
    assert meta["stage1_active"] is True
    assert meta["fired_steps"] == 1

    # Outside non-thinking prompt under gate="thinking": model emits "C" then "<eos>" -> never activates Stage 1
    plan_out = [{"t1": logits_w("C", margin=0.2), "t2": logits_w("A", margin=5.0)}, {"t1": logits_w("<eos>", margin=20.0)}]
    model_out = _build_synthetic_mlx_gemma4(mx, "0" * len(vocab), plan_out)
    toks_o, finish_o, fired_o, _, meta_o = rdepth.decode_rdepth(
        model_out,
        tok,
        ids,
        max_tokens=10,
        cfg=cfg,
        prompt_text=prompt_text + "<|channel>thought\n<channel|>",
    )
    assert finish_o == "stop"
    assert tok.decode(toks_o) == "C"
    assert fired_o == set()
    assert model_out.t2_head_calls == 0
    assert meta_o["stage1_active"] is False
    assert meta_o["fired_steps"] == 0
    assert meta_o["mean_T"] == 1.0

