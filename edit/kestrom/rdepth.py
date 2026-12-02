"""Zero-training, Tier-1 non-interfering mid-layer Recurrent Depth (Experimental, MLX).

Loops a read-only KV-shared layer band `[L_a .. L_b]` (e.g., Gemma 4 E4B `[24..35]`) with a
closed-form orthogonal Procrustes feedback map fitted on unlabeled prose (zero weight updates,
zero LoRA, zero gradient steps) and a two-stage Tier-1 hard gate so out-of-scope prompts and
high-confidence tokens bypass completely at T=1 (bit-identical, `events == []`).

Commands (Experimental):
  kestrom rdepth fit MODEL OUT.npz [--texts CALIB.json] [--layer-start L_a] [--layer-end L_b]
                                   [--method {procrustes,ridge}] [--val-ratio 0.15]
      fit closed-form feedback map R_{b->a} on unit rows of unlabeled natural prose (ridge: lambda 10) and write kestrom-rdepth-v1 .npz
  kestrom rdepth inspect MODEL [RDEPTH.npz]
      inspect KV-shared band compatibility (and verify RDEPTH.npz fingerprint, band, and, for a procrustes map, orthogonality; exit 1 if one fails)

Use with `kestrom generate --rdepth RDEPTH.npz` (default `--rdepth-mode loopcd`, `--rdepth-loops 2`,
`--rdepth-tau 0.98`, `--rdepth-alpha 0.25`, `--rdepth-beta 0.5`, `--rdepth-gate auto`). Zero-training
depth scaling saturates at T=2; T=3 and T=4 warn to stderr, and T>4 is refused. Unsupported architectures
(models without read-only KV-shared layers) are explicitly refused.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from . import kv

FORMAT = "kestrom-rdepth-v1"
PREFILL_STEP_SIZE = 2048
METHODS = ("procrustes", "ridge")
MODES = ("loopcd", "procrustes")
GATES = ("auto", "thinking", "always")

DEFAULT_MODE = "loopcd"
DEFAULT_LOOPS = 2
MAX_LOOPS = 4
ORTHO_TOL = 1e-4  # `rdepth inspect`: max |R^T R - I| of a procrustes map (float32 storage gives ~1e-6)
DEFAULT_TAU = 0.98
DEFAULT_ALPHA = 0.25
DEFAULT_BETA = 0.5
DEFAULT_GATE = "auto"

CALIBRATION_FILE = Path(__file__).resolve().parent / "data" / "rdepth_calibration.json"

# Pure syntactic Stage-1 gate patterns (inspected on user utterance / prompt text only)
_MULTI_STEP_RE = re.compile(r"(?m)^\s*1\.\s+.+\n\s*2\.\s+")
_PAREN_MULTI_OP_RE = re.compile(
    r"\([^()]*[+\-*][^()]*\)\s*[+\-*]|[+\-*]\s*\([^()]*[+\-*][^()]*\)"
)
# Closed empty Gemma 4 non-thinking block appended by chat template when enable_thinking=False
_GEMMA4_EMPTY_THOUGHT_RE = re.compile(r"<\|channel>thought\s*<channel\|>")
_EMPTY_THINK_RE = re.compile(r"<think>\s*</think>")
_GEMMA4_USER_TURN_RE = re.compile(r"<\|turn>user\n(.*?)<turn\|>", re.DOTALL)
_CHATML_USER_TURN_RE = re.compile(r"<\|im_start\|>user\n(.*?)<\|im_end\|>", re.DOTALL)


@dataclass(frozen=True)
class RDepthConfig:
    """Validated runtime configuration for `kestrom generate --rdepth`."""

    matrix: np.ndarray
    meta: dict[str, Any]
    layer_start: int
    layer_end: int
    scale: float
    mode: str = DEFAULT_MODE
    loops: int = DEFAULT_LOOPS
    tau: float = DEFAULT_TAU
    alpha: float = DEFAULT_ALPHA
    beta: float = DEFAULT_BETA
    gate: str = DEFAULT_GATE


def _lm_and_inner(model: Any) -> tuple[Any, Any, Any]:
    lm = getattr(model, "language_model", model)
    inner = getattr(lm, "model", lm)
    args = getattr(lm, "args", None) or getattr(inner, "args", None) or getattr(model, "args", None)
    return lm, inner, args


def detect_kv_shared_band(
    model: Any,
    layer_start: int | None = None,
    layer_end: int | None = None,
) -> dict[str, Any]:
    """Detect and validate a read-only KV-shared layer band (`cache=None`) on `model`.

    Explicitly refuses (`SystemExit`) models without read-only KV-shared layers (`num_kv_shared_layers <= 0`
    or missing/invalid `previous_kvs`) as well as out-of-band manual layer ranges.
    """
    _, inner, args = _lm_and_inner(model)
    layers = getattr(inner, "layers", None)
    if layers is None or len(layers) == 0:
        raise SystemExit("rdepth: model has no decoder layers")
    num_hidden_layers = int(getattr(args, "num_hidden_layers", len(layers)) or len(layers))
    if num_hidden_layers != len(layers):
        raise SystemExit(
            f"rdepth: config num_hidden_layers ({num_hidden_layers}) != len(layers) ({len(layers)})"
        )
    num_kv_shared = int(getattr(args, "num_kv_shared_layers", 0) or 0)
    if num_kv_shared <= 0:
        raise SystemExit(
            "rdepth: unsupported model architecture (num_kv_shared_layers == 0; "
            "Tier-1 zero-copy looping requires read-only KV-shared layers)"
        )
    first_shared = num_hidden_layers - num_kv_shared
    if first_shared <= 0 or first_shared >= num_hidden_layers:
        raise SystemExit(
            f"rdepth: invalid KV-shared split (num_hidden_layers={num_hidden_layers}, "
            f"num_kv_shared_layers={num_kv_shared})"
        )

    previous_kvs = getattr(inner, "previous_kvs", None)
    if previous_kvs is None or len(previous_kvs) < num_hidden_layers:
        raise SystemExit(
            "rdepth: unsupported model architecture (missing previous_kvs read-only shared-KV map)"
        )
    shared_refs = [int(previous_kvs[i]) for i in range(first_shared, num_hidden_layers)]
    if not shared_refs or min(shared_refs) < 0 or max(shared_refs) >= first_shared:
        raise SystemExit(
            f"rdepth: KV-shared band [{first_shared}..{num_hidden_layers - 1}] is not strictly read-only "
            f"(previous_kvs references {sorted(set(shared_refs))}, expected all < {first_shared})"
        )

    # Auto-select band: keep top max(2, num_kv_shared // 3) layers as dedicated readout (Gemma 4 E4B: 24..35)
    auto_readout = max(2, num_kv_shared // 3)
    auto_la = first_shared
    auto_lb = num_hidden_layers - 1 - auto_readout

    la = auto_la if layer_start is None else int(layer_start)
    lb = auto_lb if layer_end is None else int(layer_end)

    if lb < la:
        raise SystemExit(
            f"rdepth: invalid loop band [{la}..{lb}] (layer_end < layer_start; "
            f"first_shared={first_shared}, num_hidden_layers={num_hidden_layers})"
        )
    if la < first_shared or lb >= num_hidden_layers:
        raise SystemExit(
            f"rdepth: loop band [{la}..{lb}] outside read-only KV-shared range "
            f"[{first_shared}..{num_hidden_layers - 1}]"
        )

    hidden_size = int(getattr(args, "hidden_size", 0) or 0)
    model_type = str(getattr(args, "model_type", type(inner).__name__))
    return {
        "supported": True,
        "model_type": model_type,
        "num_hidden_layers": num_hidden_layers,
        "num_kv_shared_layers": num_kv_shared,
        "first_shared_layer": first_shared,
        "layer_start": la,
        "layer_end": lb,
        "num_layers_looped": lb - la + 1,
        "readout_layers": num_hidden_layers - 1 - lb,
        "hidden_size": hidden_size,
    }


def _mean_cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = np.linalg.norm(a, axis=-1)
    nb = np.linalg.norm(b, axis=-1)
    denom = np.maximum(na * nb, 1e-12)
    return float(np.mean(np.sum(a * b, axis=-1) / denom))


def solve_feedback_matrix(
    h_out: np.ndarray,
    h_in: np.ndarray,
    method: str = "procrustes",
    val_ratio: float = 0.15,
    ridge_lambda: float = 10.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Solve closed-form feedback map R_{b->a} (row-vector convention `h_out @ R ~ h_in`) with quality guard."""
    if method not in METHODS:
        raise SystemExit(f"rdepth: method must be one of {METHODS}, got {method!r}")
    if not (0.0 < float(val_ratio) < 0.5):
        raise SystemExit(f"rdepth: val_ratio must be in (0, 0.5), got {val_ratio!r}")

    A = np.asarray(h_out, dtype=np.float64)
    B = np.asarray(h_in, dtype=np.float64)
    if A.ndim != 2 or B.ndim != 2 or A.shape != B.shape:
        raise SystemExit(f"rdepth: expected matching 2D arrays, got {A.shape} and {B.shape}")
    if A.shape[0] < 8 or A.shape[1] < 1:
        raise SystemExit(f"rdepth: insufficient calibration tokens ({A.shape[0]} < 8)")
    if not (np.all(np.isfinite(A)) and np.all(np.isfinite(B))):
        raise SystemExit("rdepth: non-finite values in calibration hidden states")

    n_total, d = A.shape
    n_val = max(1, int(round(n_total * float(val_ratio))))
    n_tr = n_total - n_val
    if n_tr < 4:
        raise SystemExit(f"rdepth: too few training tokens after val split ({n_tr})")

    A_tr, B_tr = A[:n_tr], B[:n_tr]
    A_va, B_va = A[n_tr:], B[n_tr:]

    norms_in = np.linalg.norm(B_tr, axis=-1)
    norms_out = np.maximum(np.linalg.norm(A_tr, axis=-1), 1e-12)
    scale = float(np.mean(norms_in / norms_out))
    if not math.isfinite(scale) or scale <= 0.0:
        raise SystemExit(f"rdepth: invalid norm scale {scale!r}")

    # Fit on unit rows (as kestrom-lab rdepth `_solve_map`, which L0-L4 validated): high-norm rows do not dominate R,
    # and the norm ratio is carried by `scale` alone, so the runtime `scale * h_out @ R` restores h_in's magnitude.
    U_out = A_tr / np.maximum(np.linalg.norm(A_tr, axis=-1, keepdims=True), 1e-12)
    U_in = B_tr / np.maximum(np.linalg.norm(B_tr, axis=-1, keepdims=True), 1e-12)
    if method == "procrustes":
        try:
            from scipy.linalg import orthogonal_procrustes

            R_f64, _ = orthogonal_procrustes(U_out, U_in)
        except ImportError:
            u, _, vt = np.linalg.svd(U_out.T @ U_in, full_matrices=False)
            R_f64 = u @ vt
    else:
        gram = U_out.T @ U_out + float(ridge_lambda) * np.eye(d, dtype=np.float64)
        R_f64 = np.linalg.solve(gram, U_out.T @ U_in)

    R_f32 = R_f64.astype(np.float32)
    if not np.all(np.isfinite(R_f32)):
        raise SystemExit("rdepth: non-finite values in fitted feedback matrix")

    train_cos_raw = _mean_cosine(A_tr, B_tr)
    train_cos_aligned = _mean_cosine(A_tr @ R_f64, B_tr)
    val_cos_raw = _mean_cosine(A_va, B_va)
    val_cos_aligned = _mean_cosine(A_va @ R_f64, B_va)
    ortho_err = float(np.max(np.abs(R_f32.astype(np.float64).T @ R_f32.astype(np.float64) - np.eye(d))))

    metrics = [scale, train_cos_raw, train_cos_aligned, val_cos_raw, val_cos_aligned, ortho_err]
    if not all(math.isfinite(m) for m in metrics):
        raise SystemExit("rdepth: non-finite calibration metrics")
    if val_cos_aligned <= val_cos_raw:
        raise SystemExit(
            f"rdepth: quality guard failed (val_cos_aligned={val_cos_aligned:.6f} <= "
            f"val_cos_raw={val_cos_raw:.6f}); refusing to write map"
        )

    stats = {
        "hidden_size": int(d),
        "method": method,
        "scale": round(scale, 6),
        "n_tokens": int(n_total),
        "n_train_tokens": int(n_tr),
        "n_val_tokens": int(n_val),
        "train_cos_raw": round(train_cos_raw, 6),
        "train_cos_aligned": round(train_cos_aligned, 6),
        "val_cos_raw": round(val_cos_raw, 6),
        "val_cos_aligned": round(val_cos_aligned, 6),
        "orthogonality_max_err": float(f"{ortho_err:.3e}"),
        "ridge_lambda": float(ridge_lambda) if method == "ridge" else None,
    }
    return R_f32, stats


def load_calibration_texts(texts_path: str | Path | None = None) -> tuple[list[str], str]:
    """Load unlabeled calibration prose list (bundled 48 paragraphs by default) and return (texts, sha256)."""
    src = Path(texts_path) if texts_path is not None else CALIBRATION_FILE
    if not src.is_file():
        raise SystemExit(f"rdepth: calibration texts file not found: {src}")
    data = json.loads(src.read_text(encoding="utf-8"))
    if not isinstance(data, list) or not data or not all(isinstance(t, str) and t.strip() for t in data):
        raise SystemExit(f"rdepth: {src} must be a non-empty JSON list of non-empty strings")
    digest = hashlib.sha256(
        json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return list(data), digest


def save_map(out_path: str | Path, matrix: np.ndarray, meta: dict[str, Any]) -> None:
    """Save `kestrom-rdepth-v1` feedback map and metadata JSON (`allow_pickle=False` compatible)."""
    mat = np.asarray(matrix, dtype=np.float32)
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1] or not np.all(np.isfinite(mat)):
        raise SystemExit(f"rdepth: invalid matrix shape/values {mat.shape}")
    if meta.get("format") != FORMAT:
        raise SystemExit(f"rdepth: meta['format'] must be {FORMAT!r}")
    meta_str = json.dumps(meta, ensure_ascii=False, sort_keys=True, allow_nan=False)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(str(out), matrix=mat, meta=np.array(meta_str))


def load_map(
    npz_path: str | Path,
    model_dir: str | Path | None = None,
    model: Any | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Load and verify a `kestrom-rdepth-v1` .npz map (`allow_pickle=False`, SHA-256 model fingerprint)."""
    p = Path(npz_path)
    if not p.is_file():
        raise SystemExit(f"rdepth: map file not found: {p}")
    try:
        with np.load(str(p), allow_pickle=False) as data:
            if "matrix" not in data.files or "meta" not in data.files:
                raise SystemExit(f"rdepth: {p} missing required 'matrix' or 'meta' arrays")
            mat = np.array(data["matrix"], dtype=np.float32, copy=True)
            meta = json.loads(str(data["meta"].item()))
    except ValueError as exc:  # json.JSONDecodeError is a ValueError
        raise SystemExit(f"rdepth: refused to load {p} safely (allow_pickle=False): {exc}") from None

    if not isinstance(meta, dict) or meta.get("format") != FORMAT:
        raise SystemExit(f"rdepth: unsupported format in {p} (expected a JSON object with format {FORMAT!r})")
    if not all(isinstance(meta.get(k), int) and not isinstance(meta.get(k), bool) for k in ("layer_start", "layer_end")):
        raise SystemExit(f"rdepth: {p} meta needs integer layer_start and layer_end")
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1] or not np.all(np.isfinite(mat)):
        raise SystemExit(f"rdepth: invalid or non-finite matrix in {p}: shape={mat.shape}")
    if int(meta.get("hidden_size", -1)) != mat.shape[0]:
        raise SystemExit(
            f"rdepth: matrix shape {mat.shape} disagrees with meta hidden_size={meta.get('hidden_size')!r}"
        )
    scale = meta.get("scale")
    if not isinstance(scale, (int, float)) or isinstance(scale, bool) or not math.isfinite(float(scale)) or float(scale) <= 0:
        raise SystemExit(f"rdepth: invalid scale in {p}: {scale!r}")

    if model_dir is not None:
        expected_fp = kv.model_fingerprint(Path(model_dir))
        if meta.get("model_fingerprint") != expected_fp:
            raise SystemExit(
                f"rdepth: model fingerprint mismatch for {p} against {model_dir} "
                "(model weights, config, or tokenizer changed)"
            )
    if model is not None:
        detect_kv_shared_band(model, meta.get("layer_start"), meta.get("layer_end"))
    return mat, meta


# --- Stage-1 Tier-1 Hard Gate (pure Python, zero eval peeking) ---

def _extract_user_utterance(prompt_text: str) -> str:
    """Extract the final user turn when chat-template delimiters are present; otherwise return text as-is."""
    gemma_turns = _GEMMA4_USER_TURN_RE.findall(prompt_text)
    if gemma_turns:
        return gemma_turns[-1]
    chatml_turns = _CHATML_USER_TURN_RE.findall(prompt_text)
    if chatml_turns:
        return chatml_turns[-1]
    return prompt_text


def has_unclosed_think_prompt(prompt_text: str) -> bool:
    """Return True iff `prompt_text` ends with an UNCLOSED `<think>` or `<|channel>thought` block.

    Explicitly strips Gemma 4's closed empty non-thinking block (`<|channel>thought\\n<channel|>`)
    so enable_thinking=False prompts never false-fire.
    """
    cleaned = _GEMMA4_EMPTY_THOUGHT_RE.sub("", prompt_text)
    cleaned = _EMPTY_THINK_RE.sub("", cleaned)
    last_open_t = cleaned.rfind("<think>")
    last_close_t = cleaned.rfind("</think>")
    if last_open_t != -1 and last_open_t > last_close_t:
        return True
    last_open_g = cleaned.rfind("<|channel>thought")
    last_close_g = cleaned.rfind("<channel|>")
    if last_open_g != -1 and last_open_g > last_close_g:
        return True
    return False


def stage1_prompt_active(prompt_text: str, gate: str = DEFAULT_GATE) -> bool:
    """Deterministic Stage-1 prompt gate inspecting ONLY raw/formatted prompt text.

    - `always`: always active (debug/benchmark only; Stage 2 still records events for G2).
    - `auto`: active on multi-step numbered instructions, parenthesized compound arithmetic,
      or unclosed `<think>` / `<|channel>thought` suffix (explicitly excluding Gemma 4's
      closed empty `<|channel>thought\\n<channel|>` non-thinking suffix).
    - `thinking`: active on `auto` conditions pre-decode (and dynamically activates during
      decoding only if the model emits `<|channel>thought` or `<think>` at generation start).
    """
    if gate not in GATES:
        raise SystemExit(f"rdepth: --rdepth-gate must be one of {GATES}, got {gate!r}")
    if gate == "always":
        return True
    if has_unclosed_think_prompt(prompt_text):
        return True
    user_text = _extract_user_utterance(prompt_text)
    return bool(_MULTI_STEP_RE.search(user_text) or _PAREN_MULTI_OP_RE.search(user_text))


def validate_rdepth_options(
    mode: str = DEFAULT_MODE,
    loops: int = DEFAULT_LOOPS,
    tau: float = DEFAULT_TAU,
    alpha: float = DEFAULT_ALPHA,
    beta: float = DEFAULT_BETA,
    gate: str = DEFAULT_GATE,
    stderr: Any = None,
) -> None:
    """Validate `--rdepth-*` options, emitting a saturation warning for T>2 and rejecting T>4."""
    if mode not in MODES:
        raise SystemExit(f"rdepth: --rdepth-mode must be one of {MODES}, got {mode!r}")
    if gate not in GATES:
        raise SystemExit(f"rdepth: --rdepth-gate must be one of {GATES}, got {gate!r}")
    if not isinstance(loops, int) or isinstance(loops, bool) or loops < 1:
        raise SystemExit(f"rdepth: --rdepth-loops must be an integer >= 1, got {loops!r}")
    if loops > MAX_LOOPS:
        raise SystemExit(
            f"rdepth: --rdepth-loops {loops} exceeds maximum {MAX_LOOPS} "
            "(zero-training depth scaling saturates at T=2)"
        )
    if loops > 2:
        err_stream = sys.stderr if stderr is None else stderr
        print(
            f"WARNING: --rdepth-loops {loops} > 2; zero-training anchored feedback saturates at T=2 "
            "(use default --rdepth-loops 2 for optimal latency/quality).",
            file=err_stream,
            flush=True,
        )
    if not math.isfinite(float(tau)) or not (0.0 <= float(tau) <= 1.0):
        raise SystemExit(f"rdepth: --rdepth-tau must be in [0, 1], got {tau!r}")
    if not math.isfinite(float(alpha)) or not (0.0 < float(alpha) <= 1.0):
        raise SystemExit(f"rdepth: --rdepth-alpha must be in (0, 1], got {alpha!r}")
    if not math.isfinite(float(beta)) or float(beta) < 0.0:
        raise SystemExit(f"rdepth: --rdepth-beta must be finite >= 0, got {beta!r}")


def check_rules_compatibility(side: dict[str, Any]) -> None:
    """V1 coexistence guard (§2.5): refuse `--rdepth` combined with `add`/`out`/`move`/`ban` or any other logit rule."""
    conflicts: list[str] = []
    if side.get("adds"):
        conflicts.append("add")
    tokens = side.get("tokens")
    if tokens is not None and len(tokens) > 0:
        conflicts.append("out")
    if side.get("moves"):
        conflicts.append("move")
    if side.get("bans"):
        conflicts.append("ban")
    if side.get("used") and not conflicts:
        conflicts.append("logit-rule")
    if conflicts:
        raise SystemExit(
            f"rdepth: v1 does not support combining --rdepth with {', '.join(conflicts)} rules "
            "(only kv:, alu:, open:, phrase:, and loopguard: may be combined with --rdepth)"
        )


def build_config(
    npz_path: str | Path,
    model_dir: str | Path | None = None,
    model: Any | None = None,
    mode: str = DEFAULT_MODE,
    loops: int = DEFAULT_LOOPS,
    tau: float = DEFAULT_TAU,
    alpha: float = DEFAULT_ALPHA,
    beta: float = DEFAULT_BETA,
    gate: str = DEFAULT_GATE,
) -> RDepthConfig:
    """Validate CLI options, load and fingerprint-verify `RDEPTH.npz`, and return `RDepthConfig`."""
    validate_rdepth_options(mode=mode, loops=loops, tau=tau, alpha=alpha, beta=beta, gate=gate)
    matrix, meta = load_map(npz_path, model_dir=model_dir, model=model)
    return RDepthConfig(
        matrix=matrix,
        meta=meta,
        layer_start=int(meta["layer_start"]),
        layer_end=int(meta["layer_end"]),
        scale=float(meta["scale"]),
        mode=mode,
        loops=int(loops),
        tau=float(tau),
        alpha=float(alpha),
        beta=float(beta),
        gate=gate,
    )


# --- MLX Gemma 4 KV-shared layer helpers (lazy MLX imports) ---

def _prefill_prefix_exact(model: Any, prompt_ids: Sequence[int], cache: list[Any]) -> None:
    """Match `mlx_lm.generate.generate_step` exact 2-stage prefill (`ids[:-1]` in 2048-tok chunks)."""
    import mlx.core as mx

    if len(prompt_ids) <= 1:
        return
    p = mx.array(prompt_ids[:-1], dtype=mx.int32)
    while p.size > 0:
        n = min(PREFILL_STEP_SIZE, int(p.size))
        model(p[:n][None], cache=cache)
        mx.eval([c.state for c in cache])
        p = p[n:]


def _gemma4_run_lower(model: Any, tok_arr: Any, cache: list[Any], la: int) -> tuple[Any, list[Any], list[Any], list[tuple[Any, Any]], list[Any]]:
    lm, inner, _ = _lm_and_inner(model)
    n_layers = len(inner.layers)

    input_embeddings = inner.embed_tokens(tok_arr)
    h = input_embeddings * inner.embed_scale
    if getattr(inner, "hidden_size_per_layer_input", 0):
        pli = inner._get_per_layer_inputs(tok_arr, input_embeddings)
        pli = inner._project_per_layer_inputs(h, pli)
        per_layer_inputs = [pli[:, :, i, :] for i in range(n_layers)]
    else:
        per_layer_inputs = [None] * n_layers

    full_cache = list(cache) + [None] * (n_layers - len(cache))
    masks = inner._make_masks(h, full_cache)
    intermediates: list[tuple[Any, Any]] = [(None, None)] * n_layers

    for idx in range(la):
        kvs, offset = intermediates[inner.previous_kvs[idx]]
        h, kvs, offset = inner.layers[idx](
            h,
            masks[idx],
            full_cache[idx],
            per_layer_input=per_layer_inputs[idx],
            shared_kv=kvs,
            offset=offset,
        )
        intermediates[idx] = (kvs, offset)

    return h, full_cache, masks, intermediates, per_layer_inputs


def _gemma4_run_band_and_readout(
    model: Any,
    h: Any,
    la: int,
    lb: int,
    full_cache: list[Any],
    masks: list[Any],
    intermediates: list[tuple[Any, Any]],
    per_layer_inputs: list[Any],
) -> tuple[Any, Any]:
    lm, inner, _ = _lm_and_inner(model)
    n_layers = len(inner.layers)
    for idx in range(la, lb + 1):
        kvs, offset = intermediates[inner.previous_kvs[idx]]
        h, kvs, offset = inner.layers[idx](
            h,
            masks[idx],
            full_cache[idx],
            per_layer_input=per_layer_inputs[idx],
            shared_kv=kvs,
            offset=offset,
        )
        intermediates[idx] = (kvs, offset)
    h_out = h
    for idx in range(lb + 1, n_layers):
        kvs, offset = intermediates[inner.previous_kvs[idx]]
        h, kvs, offset = inner.layers[idx](
            h,
            masks[idx],
            full_cache[idx],
            per_layer_input=per_layer_inputs[idx],
            shared_kv=kvs,
            offset=offset,
        )
        intermediates[idx] = (kvs, offset)

    out = inner.norm(h)
    if lm.tie_word_embeddings:
        out = inner.embed_tokens.as_linear(out)
    else:
        out = lm.lm_head(out)
    if lm.final_logit_softcapping is not None:
        # The model module's own (compiled) softcap, as `model()` calls it: an uncompiled tanh differs in float16.
        out = sys.modules[type(lm).__module__].logit_softcap(lm.final_logit_softcapping, out)
    return h_out, out[0, -1, :]


def collect_calibration_states(
    model: Any,
    tokenizer: Any,
    texts: Sequence[str],
    layer_start: int,
    layer_end: int,
    max_seq_len: int = 128,
) -> tuple[np.ndarray, np.ndarray]:
    """Run one teacher-forced pass per calibration text to collect `(h_out_lb, h_in_la)` pairs."""
    import mlx.core as mx
    from mlx_lm.models.cache import make_prompt_cache

    _, inner, _ = _lm_and_inner(model)
    xs_out: list[np.ndarray] = []
    xs_in: list[np.ndarray] = []

    for text in texts:
        ids = tokenizer.encode(text)
        if isinstance(ids, dict) or hasattr(ids, "input_ids"):
            ids = ids["input_ids"]
        ids = [int(i) for i in ids][:max_seq_len]
        if len(ids) < 2:
            continue
        tok_arr = mx.array([ids], dtype=mx.int32)
        cache = make_prompt_cache(model)
        h_in, full_cache, masks, inter, pli = _gemma4_run_lower(model, tok_arr, cache, la=layer_start)
        h_cur = h_in
        for idx in range(layer_start, layer_end + 1):
            kvs, offset = inter[inner.previous_kvs[idx]]
            h_cur, kvs, offset = inner.layers[idx](
                h_cur,
                masks[idx],
                full_cache[idx],
                per_layer_input=pli[idx],
                shared_kv=kvs,
                offset=offset,
            )
            inter[idx] = (kvs, offset)
        h_in_f32 = h_in[0].astype(mx.float32)
        h_out_f32 = h_cur[0].astype(mx.float32)
        mx.eval(h_in_f32, h_out_f32)
        xs_in.append(np.array(h_in_f32, dtype=np.float32, copy=True))
        xs_out.append(np.array(h_out_f32, dtype=np.float32, copy=True))

    if not xs_in:
        raise SystemExit("rdepth: no valid tokens collected from calibration texts")
    return np.concatenate(xs_out, axis=0), np.concatenate(xs_in, axis=0)


def decode_rdepth(
    model: Any,
    tok: Any,
    ids: list[int],
    max_tokens: int,
    cfg: RDepthConfig,
    prompt_text: str,
    phrases: Sequence[str] = (),
    window: int | None = None,
    think_end: int | None = None,
    opening: Any = None,
    think_start: int | None = None,
    cache_fn: Any = None,
    alu: int | None = None,
    alu_fires: list[dict[str, Any]] | None = None,
) -> tuple[list[int], str, set[int], list[dict[str, Any]], dict[str, Any]]:
    """Tier-1 non-interfering greedy decoding with mid-layer recurrent depth and rules coexistence.

    Coexistence guarantees (§2.5):
      - `kv:` (`cache_fn`): step-0 launch priority; records event 0.
      - `alu:`: forces T=1 skip while injecting exact integer tokens (`alu_pending` non-empty or match ready).
      - `open:`: applied post-rdepth via `generate.processors`.
      - `phrase:` / `loopguard:`: truncates surviving `rdepth` events and per-step `T` history on rewind (`back`).
    """
    import mlx.core as mx
    from mlx_lm.models.cache import make_prompt_cache

    from . import generate, loopguard

    if len(ids) <= 2:
        raise SystemExit("a prompt of more than two tokens (the record of the rules counts the calls after the prompt)")

    stage1_prompt = stage1_prompt_active(prompt_text, gate=cfg.gate)
    # Fast unmodified path when Stage 1 is inactive and not in dynamic `thinking` watch mode
    if not stage1_prompt and cfg.gate != "thinking":
        toks, finish, fired, detail = generate.decode(
            model, tok, ids, max_tokens, phrases, window, think_end, opening, think_start, cache_fn, alu, alu_fires
        )
        rdepth_meta = {"stage1_active": False, "fired_steps": 0, "mean_T": 1.0, "mode": cfg.mode}
        return toks, finish, fired, detail, rdepth_meta

    R_mx = mx.array(cfg.matrix, dtype=mx.float32)
    mx.eval(R_mx)
    la, lb = cfg.layer_start, cfg.layer_end
    loops = int(cfg.loops)
    tau = float(cfg.tau)
    alpha = float(cfg.alpha)
    one_minus_alpha = 1.0 - alpha
    scale = float(cfg.scale)
    beta = float(cfg.beta)

    toks: list[int] = []
    bans: dict[int, set[int]] = {}
    detail: list[dict[str, Any]] = []
    fired: set[int] = set()
    rdepth_fired: set[int] = set()
    rdepth_step_ts: list[int] = []
    ever_stage1_active = bool(stage1_prompt)

    think = (think_start, think_end)
    thinking0 = bool(opening) and generate.answer(tok, ids, think)[0]
    open_ = generate.thinks(ids, think, True)
    copies = loopguard.Copies([]) if window else None
    copy_found = False
    thinking = open_
    eos_ids = set(tok.eos_token_ids)

    while True:
        p = len(toks)
        spelled: list[int] = []
        round_alu: list[dict[str, Any]] = []
        alu_state: dict[str, Any] = {}
        procs = generate.processors(
            toks, sorted(bans.get(p, ())), copy_found, tok, opening, spelled, think, thinking0, alu, round_alu, alu_state=alu_state
        )
        prompt_cache = cache_fn() if cache_fn is not None else make_prompt_cache(model)
        seq = ids + toks
        _prefill_prefix_exact(model, seq, prompt_cache)
        cur_id = seq[-1]

        # Dynamic thinking-block tracking for `--rdepth-gate thinking`
        in_thought = bool(stage1_prompt) or has_unclosed_think_prompt(prompt_text + tok.decode(toks))
        thought_seen = in_thought

        done = len(tok.decode(toks)) if phrases else 0
        back: int | None = None
        finish = "length"

        for step_offset in range(max_tokens - p):
            pos = p + step_offset
            cur_tok = mx.array([[cur_id]], dtype=mx.int32)

            # Determine whether Stage 2 is eligible at this step
            alu_injecting = bool(alu_state.get("pending")) or (
                alu is not None and bool(toks) and generate.match_inline_alu(tok.decode(toks), alu)[1] is not None
            )
            eligible = (not alu_injecting) and (stage1_prompt or (cfg.gate == "thinking" and in_thought))

            if not eligible:
                z_final = model(cur_tok, cache=prompt_cache)[0, -1, :]
                step_T = 1
                step_fired = False
            else:
                ever_stage1_active = True
                h_in_1, fc, masks, inter, pli = _gemma4_run_lower(model, cur_tok, prompt_cache, la=la)
                h_out_prev, z_1 = _gemma4_run_band_and_readout(model, h_in_1, la, lb, fc, masks, inter, pli)
                p_max = float(mx.max(mx.softmax(z_1.astype(mx.float32), axis=-1)).item())

                if loops <= 1 or p_max >= tau:
                    z_final = z_1
                    step_T = 1
                    step_fired = False
                else:
                    h_dtype = h_in_1.dtype
                    h_in_1_f32 = h_in_1.astype(mx.float32)
                    z_cur = z_1
                    for _t in range(2, loops + 1):
                        fb_vec = scale * (h_out_prev.astype(mx.float32) @ R_mx)
                        h_next = one_minus_alpha * h_in_1_f32 + alpha * fb_vec
                        h_out_prev, z_cur = _gemma4_run_band_and_readout(
                            model, h_next.astype(h_dtype), la, lb, fc, masks, inter, pli
                        )
                    if cfg.mode == "loopcd":
                        z_final = (
                            z_cur.astype(mx.float32)
                            + beta * (z_cur.astype(mx.float32) - z_1.astype(mx.float32))
                        ).astype(z_cur.dtype)
                    else:
                        z_final = z_cur
                    step_T = loops
                    step_fired = True

            logits_2d = z_final[None, :]
            if procs:
                tok_ctx = mx.array(ids + toks, dtype=mx.int32)
                for proc in procs:
                    logits_2d = proc(tok_ctx, logits_2d)
            z_out = logits_2d[0]
            logprobs = z_out - mx.logsumexp(z_out, keepdims=True)
            nxt_arr = mx.argmax(logprobs)
            mx.eval(z_out, nxt_arr)
            nxt = int(nxt_arr.item())

            if step_fired:
                rdepth_fired.add(pos)
            rdepth_step_ts.append(step_T)

            if nxt in eos_ids:
                finish = "stop"
                break
            toks.append(nxt)
            cur_id = nxt

            # Update dynamic thinking-span state for `--rdepth-gate thinking`
            if cfg.gate == "thinking" and not stage1_prompt:
                if not thought_seen and len(toks) <= 8:
                    head_txt = tok.decode(toks)
                    if ("<|channel>thought" in head_txt and "<channel|>" not in head_txt) or (
                        "<think>" in head_txt and "</think>" not in head_txt
                    ):
                        in_thought = True
                        thought_seen = True
                        ever_stage1_active = True
                elif in_thought:
                    tail_txt = tok.decode(toks[-4:])
                    if "<channel|>" in tail_txt or "</think>" in tail_txt:
                        in_thought = False

            if phrases:
                text = tok.decode(toks)
                hit = min(
                    ((i, s) for i, s in ((text.find(s, max(0, done - len(s) + 1)), s) for s in phrases) if i >= 0),
                    default=None,
                )
                done = len(text)
                if hit is not None:
                    q = generate.start_token(tok, toks, hit[0])
                    if len(bans.get(q, ())) >= generate.MAX_PER_POSITION:
                        detail.append(dict(kind="phrase", position=q, string=hit[1], banned=None, prefix=toks[:q], gave_up=True))
                    else:
                        detail.append(dict(kind="phrase", position=q, string=hit[1], banned=toks[q], prefix=toks[:q]))
                        bans = {k: v for k, v in bans.items() if k <= q}
                        bans.setdefault(q, set()).add(toks[q])
                        back = q
            if back is None and copies is not None and not copy_found:
                copies.add(nxt)
                thinking = generate.thinks([nxt], think, thinking)
                q = copies.start(window) if thinking else None
                if q is not None:
                    detail.append(dict(kind="loop", position=q, prefix=toks[:q]))
                    copy_found, back = True, q
            if back is not None:
                break

        end = back if back is not None else len(toks) + (finish == "stop")
        rdepth_fired = {j for j in rdepth_fired if j < end}
        fired = {j for j in fired if j < end} | rdepth_fired | {j for j in spelled if j < end}
        if alu is not None and alu_fires is not None:
            alu_fires[:] = [e for e in alu_fires + round_alu if e["position"] + e["length"] <= end]
        if back is None:
            if cache_fn is not None:
                fired.add(0)
            mean_t = round(sum(rdepth_step_ts) / len(rdepth_step_ts), 4) if rdepth_step_ts else 1.0
            rdepth_meta = {
                "stage1_active": ever_stage1_active,
                "fired_steps": len(rdepth_fired),
                "mean_T": mean_t,
                "mode": cfg.mode,
            }
            return toks, finish, fired, detail, rdepth_meta

        del toks[back:]
        del rdepth_step_ts[back:]
        if copies is not None and not copy_found:
            copies, thinking = loopguard.Copies(toks), generate.thinks(toks, think, open_)


# --- CLI entrypoints (`*argv` + `argparse` for `kestrom_verify.call()` compatibility) ---

def fit(*argv: str) -> None:
    """Fit a closed-form Procrustes (or Ridge) feedback map on unlabeled prose and write `OUT.npz`."""
    parser = argparse.ArgumentParser(prog="kestrom rdepth fit", description=fit.__doc__)
    parser.add_argument("model", help="Local MLX safetensors model directory")
    parser.add_argument("out", help="Output .npz path (kestrom-rdepth-v1)")
    parser.add_argument("--texts", default=None, help="Unlabeled calibration texts JSON list (default: bundled 48 paragraphs)")
    parser.add_argument("--layer-start", type=int, default=None, help="Loop band start layer L_a (auto-detected if omitted)")
    parser.add_argument("--layer-end", type=int, default=None, help="Loop band end layer L_b (auto-detected if omitted)")
    parser.add_argument("--method", choices=METHODS, default="procrustes", help="Feedback solver (default: procrustes)")
    parser.add_argument("--val-ratio", type=float, default=0.15, help="Validation split ratio (default: 0.15)")
    args = parser.parse_args(argv)

    from mlx_lm import load

    model_dir = Path(args.model)
    model, tokenizer = load(str(model_dir))
    arch = detect_kv_shared_band(model, args.layer_start, args.layer_end)
    texts, cal_sha = load_calibration_texts(args.texts)
    h_out, h_in = collect_calibration_states(model, tokenizer, texts, arch["layer_start"], arch["layer_end"])
    matrix, stats = solve_feedback_matrix(h_out, h_in, method=args.method, val_ratio=args.val_ratio)

    meta = {
        "format": FORMAT,
        "model_fingerprint": kv.model_fingerprint(model_dir),
        "arch": {
            "model_type": arch["model_type"],
            "num_hidden_layers": arch["num_hidden_layers"],
            "num_kv_shared_layers": arch["num_kv_shared_layers"],
            "first_shared_layer": arch["first_shared_layer"],
            "readout_layers": arch["readout_layers"],
        },
        "layer_start": arch["layer_start"],
        "layer_end": arch["layer_end"],
        "hidden_size": stats["hidden_size"],
        "method": stats["method"],
        "scale": stats["scale"],
        "calibration_sha256": cal_sha,
        "n_texts": len(texts),
        "n_tokens": stats["n_tokens"],
        "val_cos_raw": stats["val_cos_raw"],
        "val_cos_aligned": stats["val_cos_aligned"],
        "orthogonality_max_err": stats["orthogonality_max_err"],
    }
    save_map(args.out, matrix, meta)
    print(json.dumps({"out": str(args.out), **{k: v for k, v in meta.items() if k != "model_fingerprint"}}, indent=1, sort_keys=True))


def inspect_model_and_map(model_dir: str | Path, model: Any, map_path: str | Path | None = None) -> tuple[dict[str, Any], bool]:
    """Inspect model KV-shared compatibility and optionally verify `map_path`; returns `(report_dict, ok)`."""
    try:
        arch = detect_kv_shared_band(model)
    except SystemExit as exc:
        return {"supported": False, "reason": str(exc)}, False

    out: dict[str, Any] = dict(arch)
    if map_path is None:
        return out, True

    try:
        mat, meta = load_map(map_path, model_dir=model_dir, model=model)
    except SystemExit as exc:
        out["map_valid"] = False
        out["map_error"] = str(exc)
        return out, False

    d = mat.shape[0]
    ortho_err = float(np.max(np.abs(mat.astype(np.float64).T @ mat.astype(np.float64) - np.eye(d))))
    if meta["method"] == "procrustes" and ortho_err > ORTHO_TOL:
        out["map_valid"] = False
        out["map_error"] = f"rdepth: procrustes map is not orthogonal (max |R^T R - I| = {ortho_err:.3e} > {ORTHO_TOL:g})"
        return out, False
    out["map_valid"] = True
    out["map"] = {
        "format": meta["format"],
        "layer_start": meta["layer_start"],
        "layer_end": meta["layer_end"],
        "hidden_size": meta["hidden_size"],
        "method": meta["method"],
        "scale": meta["scale"],
        "val_cos_raw": meta.get("val_cos_raw"),
        "val_cos_aligned": meta.get("val_cos_aligned"),
        "orthogonality_max_err": float(f"{ortho_err:.3e}"),
        "fingerprint_match": True,
    }
    return out, True


def inspect(*argv: str) -> None:
    """Inspect model KV-shared band compatibility and optionally validate a `RDEPTH.npz` map."""
    parser = argparse.ArgumentParser(prog="kestrom rdepth inspect", description=inspect.__doc__)
    parser.add_argument("model", help="Local MLX safetensors model directory")
    parser.add_argument("map", nargs="?", default=None, help="Optional RDEPTH.npz map to verify")
    args = parser.parse_args(argv)

    from mlx_lm import load

    model, _ = load(str(args.model))
    info, ok = inspect_model_and_map(args.model, model, args.map)
    print(json.dumps(info, indent=1, sort_keys=True, allow_nan=False))
    if not ok:
        raise SystemExit(1)
