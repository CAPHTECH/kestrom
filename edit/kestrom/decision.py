"""Closed-choice Decision Readout & multi-backend classifier routing (Experimental).

Supports unified closed-choice routing with explicit abstention (`clarify`, `unsupported`, `escalate`, ...)
and uncalibrated probabilities (`probability: null` always) across five interchangeable backends:
  - `rules`: deterministic regex / alias matching and standalone rules evaluation
  - `probe`: linear / binary hidden-state `.npz` probe on prompt prefill activations
  - `readout_1tok`: single-forward logit argmax over option letter tokens with rubric Prefix-KV caching (K <= 8)
  - `two_stage_readout`: deterministic/reranker shortlist (M <= 5) followed by `readout_1tok` (for K > 8)
  - `encoder_student`: CPU sequence-classifier student verified against manifest SHA-256 checksums

Every rubric names at least one abstention option (`abstention_ids`): `rules` takes it where nothing matches, `two_stage_readout`
where no option scores, `probe` below the probe's `min_margin`; `readout_1tok` and `encoder_student` return their top option. An `encoder_student` manifest gives `weights_sha256` for every rubric.

Commands (Experimental):
  kestrom decision inspect SPEC.json [--student DIR] [--out OUT.json]
      validate a decision spec, print deterministic rubric hashes and recommended backends (exit 1 on mismatch)
  kestrom decision run SPEC.json INPUTS.json OUT.jsonl [--model MODEL] [--backend POLICY] [--student DIR] [--probe FILE] [--probe-layer L]
                       [--skill FILE]
      run deterministic closed-choice classification over INPUTS.json and write deterministic OUT.jsonl; `--skill` (and a
      request's `skill` string) is text `readout_1tok` reads before the rubric (`rubric_sha256` stays the rubric's)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from . import kv, rules

REQUEST_SCHEMA = "kestrom.decision.request.v1"
RESULT_SCHEMA = "kestrom.decision.result.v1"
STUDENT_MANIFEST_SCHEMA = "kestrom.decision-student.v1"
INSPECT_SCHEMA = "kestrom.decision-inspect.v1"

MAX_READOUT_OPTIONS = 8
DEFAULT_TWO_STAGE_TOP_M = 5
DEFAULT_MAX_TOKENS = 128
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
BACKENDS = ("rules", "probe", "readout_1tok", "two_stage_readout", "encoder_student")


def normalize_text(text: str, *, strip_whitespace: bool = False) -> str:
    """Normalize text with NFKC and optional whitespace stripping."""
    out = unicodedata.normalize("NFKC", text).strip()
    if strip_whitespace:
        out = re.sub(r"\s+", "", out)
    return out


def canonical_json(obj: Any) -> str:
    """Serialize obj deterministically without timestamps or whitespace drift."""
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def rubric_hash(
    rubric_id: str,
    rubric: str,
    options: Sequence[dict[str, Any]],
    abstention_ids: Sequence[str],
) -> str:
    """Compute a deterministic SHA-256 identifier for a decision rubric specification."""
    payload = {
        "rubric_id": rubric_id,
        "rubric": rubric,
        "options": [{"id": o["id"], "desc": o["desc"]} for o in options],
        "abstention_ids": list(abstention_ids),
    }
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def _find_alias(alias: str, q_norm: str) -> str | None:
    """The span of `q_norm` where `alias` stands whole (case ignored): never inside a longer word of ASCII letters and digits."""
    m = re.search(rf"(?<![A-Za-z0-9_]){re.escape(normalize_text(alias))}(?![A-Za-z0-9_])", q_norm, flags=re.IGNORECASE)
    return m.group(0) if m else None


def _pick_abstention(abstention_ids: Sequence[str], *, preferred: str = "clarify") -> str:
    if not abstention_ids:
        raise ValueError("abstention_ids must be non-empty to abstain")
    if preferred in abstention_ids:
        return preferred
    return abstention_ids[0]


def validate_request(req: dict[str, Any]) -> dict[str, Any]:
    """Validate and normalize a decision request dict, raising ValueError on contract violations."""
    if not isinstance(req, dict):
        raise ValueError("decision request must be a JSON object")
    schema = req.get("schema", REQUEST_SCHEMA)
    if schema != REQUEST_SCHEMA:
        raise ValueError(f"unsupported decision request schema: {schema!r}")
    rubric_id = req.get("rubric_id")
    if not isinstance(rubric_id, str) or not rubric_id.strip():
        raise ValueError("rubric_id must be a non-empty string")
    rubric = req.get("rubric", "")
    if not isinstance(rubric, str):
        raise ValueError("rubric must be a string")
    input_text = req.get("input_text")
    if not isinstance(input_text, str):
        raise ValueError("input_text must be a string")

    raw_options = req.get("options")
    if not isinstance(raw_options, list) or not raw_options:
        raise ValueError("options must be a non-empty list")
    options: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for i, item in enumerate(raw_options):
        if not isinstance(item, dict):
            raise ValueError(f"option {i} must be an object")
        oid = item.get("id")
        desc = item.get("desc")
        if not isinstance(oid, str) or not oid.strip():
            raise ValueError(f"option {i} requires non-empty string 'id'")
        if not isinstance(desc, str) or not desc.strip():
            raise ValueError(f"option {oid!r} requires non-empty string 'desc'")
        if oid in seen_ids:
            raise ValueError(f"duplicate option id: {oid!r}")
        seen_ids.add(oid)
        opt = {
            "id": oid,
            "desc": desc,
            "aliases": [str(a) for a in item.get("aliases", []) if str(a).strip()],
            "patterns": [str(p) for p in item.get("patterns", []) if str(p)],
        }
        options.append(opt)

    abstention_raw = req.get("abstention_ids", [])
    if not isinstance(abstention_raw, list) or any(not isinstance(x, str) for x in abstention_raw):
        raise ValueError("abstention_ids must be a list of strings")
    abstention_ids = list(dict.fromkeys(abstention_raw))
    if not abstention_ids:
        raise ValueError("abstention_ids must name at least one option to abstain with")
    unknown_abs = [x for x in abstention_ids if x not in seen_ids]
    if unknown_abs:
        raise ValueError(f"abstention_ids not in options: {unknown_abs}")

    skill = req.get("skill")
    if skill is not None and not isinstance(skill, str):
        raise ValueError("skill must be a string")

    backend_policy = req.get("backend_policy", "auto")
    if backend_policy != "auto" and backend_policy not in BACKENDS:
        raise ValueError(f"unsupported backend_policy {backend_policy!r}")

    return {
        "schema": REQUEST_SCHEMA,
        "rubric_id": rubric_id.strip(),
        "rubric": rubric,
        "options": options,
        "abstention_ids": abstention_ids,
        "input_text": input_text,
        "context": req.get("context") if isinstance(req.get("context"), dict) else {},
        "backend_policy": backend_policy,
        "rules_dsl": req.get("rules_dsl"),
        "skill": skill or None,
    }


def make_result(
    *,
    rubric_id: str,
    choice: str,
    backend: str,
    rubric_sha256: str,
    top2_margin: float | None = None,
    candidates_considered: Sequence[str] | None = None,
    evidence_span: str | None = None,
    span_verified: bool = False,
    model_fingerprint: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Construct a deterministic kestrom.decision.result.v1 payload (probability is always null)."""
    out: dict[str, Any] = {
        "schema": RESULT_SCHEMA,
        "rubric_id": rubric_id,
        "choice": choice,
        "probability": None,
        "backend": backend,
        "rubric_sha256": rubric_sha256,
        "span_verified": bool(span_verified),
    }
    if top2_margin is not None:
        out["top2_margin"] = round(float(top2_margin), 6)
    if candidates_considered is not None:
        out["candidates_considered"] = list(candidates_considered)
    if evidence_span is not None:
        out["evidence_span"] = evidence_span
    if model_fingerprint is not None:
        out["model_fingerprint"] = model_fingerprint
    return out


class RulesBackend:
    """Deterministic regex, alias, and standalone rules network backend."""

    name = "rules"

    def resolve(self, req: dict[str, Any]) -> dict[str, Any] | None:
        """Return a deterministic result when patterns/aliases uniquely resolve or block; else None."""
        text = req["input_text"]
        q_norm = normalize_text(text)
        abs_set = set(req["abstention_ids"])
        r_hash = rubric_hash(req["rubric_id"], req["rubric"], req["options"], req["abstention_ids"])

        # 1. Fail-closed abstention / block patterns first (e.g., unsupported)
        block_order = [x for x in req["abstention_ids"] if x != "clarify"] + (
            ["clarify"] if "clarify" in abs_set else []
        )
        opt_by_id = {o["id"]: o for o in req["options"]}
        for oid in block_order:
            opt = opt_by_id[oid]
            for pat in opt["patterns"]:
                m = re.search(pat, q_norm, flags=re.IGNORECASE)
                if m:
                    span = m.group(0)
                    return make_result(
                        rubric_id=req["rubric_id"],
                        choice=oid,
                        backend=self.name,
                        rubric_sha256=r_hash,
                        evidence_span=span,
                        span_verified=span in text,
                    )
            for alias in opt["aliases"]:
                span = _find_alias(alias, q_norm)
                if span is not None:
                    return make_result(
                        rubric_id=req["rubric_id"],
                        choice=oid,
                        backend=self.name,
                        rubric_sha256=r_hash,
                        evidence_span=span,
                        span_verified=span in text,
                    )

        # 2. Optional standalone rules DSL evaluation
        dsl = req.get("rules_dsl")
        if isinstance(dsl, str) and dsl.strip():
            ans = self._eval_dsl(dsl, q_norm, req["context"])
            if ans is not None and ans in opt_by_id:
                return make_result(
                    rubric_id=req["rubric_id"],
                    choice=ans,
                    backend=self.name,
                    rubric_sha256=r_hash,
                )

        # 3. Unique match among non-abstention options
        hits: list[tuple[str, str]] = []
        for opt in req["options"]:
            if opt["id"] in abs_set:
                continue
            matched_span: str | None = None
            for pat in opt["patterns"]:
                m = re.search(pat, q_norm, flags=re.IGNORECASE)
                if m:
                    matched_span = m.group(0)
                    break
            if matched_span is None:
                for alias in opt["aliases"]:
                    matched_span = _find_alias(alias, q_norm)
                    if matched_span is not None:
                        break
            if matched_span is not None:
                hits.append((opt["id"], matched_span))

        if len(hits) == 1:
            oid, span = hits[0]
            return make_result(
                rubric_id=req["rubric_id"],
                choice=oid,
                backend=self.name,
                rubric_sha256=r_hash,
                evidence_span=span,
                span_verified=span in text,
            )
        return None

    @staticmethod
    def _eval_dsl(dsl_text: str, text: str, context: dict[str, Any]) -> str | None:
        compiled = rules.compile_rules(dsl_text, None)
        compiled["registers"] = list(dict.fromkeys(name for name, _, _ in compiled["sets"]))
        compiled["heads"] = {}
        for i, c in enumerate(compiled["tokens"]):
            compiled["heads"].setdefault(c.split("/", 1)[0] if "/" in c else "", []).append(i)
        entry = {"id": "decision", "text": text, "values": dict(context.get("values") or {})}
        if "steps" in context and isinstance(context["steps"], list):
            entry["steps"] = context["steps"]
        row, _ = next(rules.answers(compiled, [entry]))
        cls = row.get("class")
        if isinstance(cls, dict):
            vals = [v for v in cls.values() if v is not None]
            return vals[0] if len(vals) == 1 else None
        return cls

    def decide(self, req: dict[str, Any]) -> dict[str, Any]:
        req = validate_request(req)
        res = self.resolve(req)
        if res is not None:
            return res
        r_hash = rubric_hash(req["rubric_id"], req["rubric"], req["options"], req["abstention_ids"])
        return make_result(
            rubric_id=req["rubric_id"],
            choice=_pick_abstention(req["abstention_ids"]),
            backend=self.name,
            rubric_sha256=r_hash,
        )


class ProbeBackend:
    """Linear / binary hidden-state `.npz` probe backend on prompt prefill activations."""

    name = "probe"

    def __init__(
        self,
        probe_path: str | Path,
        *,
        layer: int | None = None,
        hidden_fn: Callable[[str, int], np.ndarray] | None = None,
        model_dir: str | Path | None = None,
        model: Any = None,
        tok: Any = None,
    ) -> None:
        self.probe_path = Path(probe_path)
        data = np.load(self.probe_path, allow_pickle=False)
        self.data = {k: data[k] for k in data.files}
        self.layer = int(layer) if layer is not None else int(self.data["layer"]) if "layer" in self.data else -1
        self.hidden_fn = hidden_fn
        self.model_dir = Path(model_dir) if model_dir is not None else None
        self._model = model
        self._tok = tok
        self._fingerprint = kv.model_fingerprint(self.model_dir) if self.model_dir is not None else None

    def _get_hidden(self, text: str) -> np.ndarray:
        if self.hidden_fn is not None:
            vec = np.asarray(self.hidden_fn(text, self.layer), dtype=np.float32)
            return vec.reshape(-1)
        if self._model is None or self._tok is None:
            if self.model_dir is None:
                raise ValueError("probe backend requires model_dir, (model, tok), or hidden_fn")
            from mlx_lm import load

            self._model, self._tok = load(str(self.model_dir))
        from . import steer

        ids = self._tok.encode(text, add_special_tokens=False)
        if not ids:
            raise ValueError("probe backend received empty tokenized input")
        acts = steer.capture(self._model, ids)
        layer_idx = self.layer if self.layer >= 0 else len(acts) + self.layer
        import mlx.core as mx

        vec = mx.mean(acts[layer_idx][0].astype(mx.float32), axis=0)
        mx.eval(vec)
        return np.asarray(vec, dtype=np.float32).reshape(-1)

    def decide(self, req: dict[str, Any]) -> dict[str, Any]:
        req = validate_request(req)
        r_hash = rubric_hash(req["rubric_id"], req["rubric"], req["options"], req["abstention_ids"])
        h = self._get_hidden(normalize_text(req["input_text"]))

        if "weights" in self.data and "labels" in self.data:
            W = np.asarray(self.data["weights"], dtype=np.float32)
            b = np.asarray(self.data.get("bias", np.zeros(W.shape[0], dtype=np.float32)), dtype=np.float32)
            labels = [str(x) for x in self.data["labels"].tolist()]
            scores = W @ h + b
            order = np.argsort(-scores, kind="stable")
            top_idx = int(order[0])
            top2_margin = float(scores[order[0]] - scores[order[1]]) if len(order) > 1 else 0.0
            choice = labels[top_idx]
            min_margin = float(self.data["min_margin"]) if "min_margin" in self.data else 0.0
            if min_margin > 0.0 and top2_margin < min_margin:
                choice = _pick_abstention(req["abstention_ids"])
            opt_ids = {o["id"] for o in req["options"]}
            if choice not in opt_ids:
                raise ValueError(f"probe label {choice!r} not in request options")
            return make_result(
                rubric_id=req["rubric_id"],
                choice=choice,
                backend=self.name,
                rubric_sha256=r_hash,
                top2_margin=top2_margin,
                model_fingerprint=self._fingerprint,
            )

        if "cond" in self.data and "threshold" in self.data:
            cond_arr = np.asarray(self.data["cond"], dtype=np.float32)
            thresh_arr = np.asarray(self.data["threshold"], dtype=np.float32)
            if cond_arr.ndim == 2:
                cond_vec = cond_arr[self.layer]
                thresh = float(thresh_arr[self.layer]) if thresh_arr.ndim >= 1 else float(thresh_arr)
            else:
                cond_vec = cond_arr.reshape(-1)
                thresh = float(thresh_arr.reshape(-1)[0])
            margin = float(h @ cond_vec) - thresh
            non_abs = [o["id"] for o in req["options"] if o["id"] not in set(req["abstention_ids"])]
            if len(req["options"]) == 2:
                pos_id, neg_id = req["options"][0]["id"], req["options"][1]["id"]
            elif len(non_abs) == 1:
                pos_id, neg_id = non_abs[0], _pick_abstention(req["abstention_ids"])
            else:
                raise ValueError("binary probe requires 2 options (or 1 non-abstention + abstention)")
            choice = pos_id if margin > 0.0 else neg_id
            return make_result(
                rubric_id=req["rubric_id"],
                choice=choice,
                backend=self.name,
                rubric_sha256=r_hash,
                top2_margin=abs(margin),
                model_fingerprint=self._fingerprint,
            )

        raise ValueError(f"unsupported probe .npz format in {self.probe_path}")


def _format_readout_prompt(rubric: str, options: Sequence[dict[str, Any]]) -> tuple[str, list[str]]:
    letters = [LETTERS[i] for i in range(len(options))]
    listed = "\n".join(f"{letters[i]}: {o['id']} — {o['desc']}" for i, o in enumerate(options))
    sys_msg = (
        f"{rubric}\n\n"
        f"Options:\n{listed}\n\n"
        f"Output only the single letter ({', '.join(letters)}) of the best matching option. "
        "Do not guess missing facts."
    )
    return sys_msg, letters


class Readout1TokBackend:
    """Single-forward option-letter logit readout with Prefix-KV rubric caching (hard cap K <= 8)."""

    name = "readout_1tok"

    def __init__(
        self,
        *,
        model_dir: str | Path | None = None,
        model: Any = None,
        tok: Any = None,
        logit_fn: Callable[[str, str, Sequence[str]], Sequence[float]] | None = None,
        max_options: int = MAX_READOUT_OPTIONS,
    ) -> None:
        self.model_dir = Path(model_dir) if model_dir is not None else None
        self._model = model
        self._tok = tok
        self.logit_fn = logit_fn
        self.max_options = int(max_options)
        self._letter_ids: dict[str, int] | None = None
        self._kv_caches: dict[str, tuple[list[int], list[Any]]] = {}
        self._cache_registry: dict[str, dict[str, Any]] = {}
        self._fingerprint = kv.model_fingerprint(self.model_dir) if self.model_dir is not None else None

    def _ensure_mlx_model(self) -> tuple[Any, Any]:
        if self._model is None or self._tok is None:
            if self.model_dir is None:
                raise ValueError("readout_1tok requires model_dir, (model, tok), or logit_fn")
            from mlx_lm import load

            self._model, self._tok = load(str(self.model_dir))
        if self._letter_ids is None:
            mapping: dict[str, int] = {}
            for ch in LETTERS[: self.max_options]:
                ids = self._tok.encode(ch, add_special_tokens=False)
                if len(ids) != 1:
                    raise ValueError(f"tokenizer did not yield a single token for option letter {ch!r}")
                mapping[ch] = int(ids[0])
            self._letter_ids = mapping
        return self._model, self._tok

    @staticmethod
    def _chat_prompt_str(tok: Any, messages: list[dict[str, str]], *, add_generation_prompt: bool) -> str:
        try:
            return tok.apply_chat_template(
                messages, add_generation_prompt=add_generation_prompt, tokenize=False, enable_thinking=False
            )
        except TypeError:
            return tok.apply_chat_template(messages, add_generation_prompt=add_generation_prompt, tokenize=False)

    def _system_prefix_ids(self, tok: Any, sys_msg: str) -> list[int]:
        sentinel = "__KESTROM_DECISION_SENTINEL__"
        u_ids = kv._chat_messages_ids(tok, [{"role": "user", "content": sentinel}], enable_thinking=False)
        s_ids = kv._chat_messages_ids(
            tok, [{"role": "system", "content": sys_msg}, {"role": "user", "content": sentinel}], enable_thinking=False
        )
        for k in range(len(u_ids)):
            tail = len(u_ids) - k
            if len(s_ids) > len(u_ids) and u_ids[:k] == s_ids[:k] and u_ids[k:] == s_ids[len(s_ids) - tail :]:
                return s_ids[: len(s_ids) - tail]
        # Fallback: encode system turn alone without generation prompt
        sys_str = self._chat_prompt_str(tok, [{"role": "system", "content": sys_msg}], add_generation_prompt=False)
        return [int(x) for x in tok.encode(sys_str, add_special_tokens=False)]

    def _score_letters_mlx(self, r_hash: str, sys_msg: str, user_msg: str, letters: Sequence[str]) -> list[float]:
        import mlx.core as mx

        model, tok = self._ensure_mlx_model()
        assert self._letter_ids is not None
        token_ids = [self._letter_ids[ch] for ch in letters]

        if r_hash not in self._kv_caches:
            self._prefill_rubric(r_hash, sys_msg)
        prefix_ids, base_cache = self._kv_caches[r_hash]

        full_ids = kv._chat_messages_ids(
            tok, [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}], enable_thinking=False
        )
        if len(full_ids) > len(prefix_ids) and full_ids[: len(prefix_ids)] == prefix_ids:
            suffix_ids = full_ids[len(prefix_ids) :]
            work_cache = kv.clone_cache(base_cache)  # never advance the rubric's cache: a sliding window cannot be trimmed back
            logits = model(mx.array([suffix_ids]), cache=work_cache)[0, -1]
            scores = logits[mx.array(token_ids)]
            mx.eval(scores)
            return [float(x) for x in scores.tolist()]

        logits = model(mx.array([full_ids]))[0, -1]
        scores = logits[mx.array(token_ids)]
        mx.eval(scores)
        return [float(x) for x in scores.tolist()]

    def _prefill_rubric(self, r_hash: str, sys_msg: str) -> None:
        import mlx.core as mx
        from mlx_lm.models.cache import make_prompt_cache

        model, tok = self._ensure_mlx_model()
        prefix_ids = self._system_prefix_ids(tok, sys_msg)
        cache = make_prompt_cache(model)
        pos = 0
        while pos < len(prefix_ids):
            chunk = prefix_ids[pos : pos + 2048]
            _ = model(mx.array([chunk]), cache=cache)
            mx.eval([c.state for c in cache])
            pos += len(chunk)
        self._kv_caches[r_hash] = (prefix_ids, cache)

    def decide(self, req: dict[str, Any]) -> dict[str, Any]:
        req = validate_request(req)
        if len(req["options"]) > self.max_options:
            raise ValueError(
                f"readout_1tok refuses {len(req['options'])} options (> {self.max_options}); "
                "use two_stage_readout or encoder_student"
            )
        r_hash = rubric_hash(req["rubric_id"], req["rubric"], req["options"], req["abstention_ids"])
        sys_msg, letters = _format_readout_prompt(req["rubric"], req["options"])
        cache_key = r_hash
        if req["skill"]:  # read before the rubric; its own cache, the rubric's hash unchanged
            sys_msg = f"{req['skill'].strip()}\n\n{sys_msg}"
            cache_key = f"{r_hash}+{hashlib.sha256(req['skill'].encode('utf-8')).hexdigest()}"
        user_msg = f"Input:\n{normalize_text(req['input_text'])}"

        if self.logit_fn is not None:
            if cache_key not in self._cache_registry:
                self._cache_registry[cache_key] = {"sys_msg": sys_msg, "letters": letters, "hits": 0}
            else:
                self._cache_registry[cache_key]["hits"] += 1
            raw_scores = [float(x) for x in self.logit_fn(sys_msg, user_msg, letters)]
        else:
            raw_scores = self._score_letters_mlx(cache_key, sys_msg, user_msg, letters)

        if len(raw_scores) != len(req["options"]):
            raise ValueError(f"logit_fn returned {len(raw_scores)} scores for {len(req['options'])} options")
        ranked = sorted(enumerate(raw_scores), key=lambda kv_pair: (-kv_pair[1], kv_pair[0]))
        best_idx, best_score = ranked[0]
        second_score = ranked[1][1] if len(ranked) > 1 else best_score
        return make_result(
            rubric_id=req["rubric_id"],
            choice=req["options"][best_idx]["id"],
            backend=self.name,
            rubric_sha256=r_hash,
            top2_margin=best_score - second_score,
            model_fingerprint=self._fingerprint,
        )


def _char_bigrams(text: str) -> Counter[str]:
    norm = normalize_text(text).lower()
    grams: Counter[str] = Counter()
    for w in re.findall(r"[a-z0-9_]+", norm):
        grams[f"w:{w}"] += 1
    for seg in re.findall(r"[\u3040-\u30ff\u4e00-\u9fff]+", norm):
        grams[f"w:{seg}"] += 1
        for i in range(max(0, len(seg) - 1)):
            grams[f"c:{seg[i:i + 2]}"] += 1
    return grams


class TwoStageReadoutBackend:
    """Shortlist M <= 5 candidates deterministically (or via rerank_fn), then resolve via readout_1tok."""

    name = "two_stage_readout"

    def __init__(
        self,
        readout_backend: Readout1TokBackend,
        *,
        top_m: int = DEFAULT_TWO_STAGE_TOP_M,
        rerank_fn: Callable[[str, Sequence[dict[str, Any]]], Sequence[tuple[str, float]]] | None = None,
    ) -> None:
        self.readout_backend = readout_backend
        self.top_m = int(top_m)
        self.rerank_fn = rerank_fn

    @staticmethod
    def _default_score_candidates(text: str, candidates: Sequence[dict[str, Any]]) -> list[tuple[str, float]]:
        q_norm = normalize_text(text).lower()
        q_grams = _char_bigrams(text)
        scored: list[tuple[str, float]] = []
        for opt in candidates:
            score = 0.0
            for alias in opt["aliases"]:
                if _find_alias(alias, q_norm) is not None:
                    score += 10.0 + min(len(alias), 20) * 0.2
            doc_text = " ".join([opt["id"], opt["desc"], *opt["aliases"]])
            d_grams = _char_bigrams(doc_text)
            overlap = sum(min(q_grams[g], d_grams[g]) for g in q_grams if g in d_grams)
            if overlap > 0:
                norm_factor = math.sqrt(max(1, sum(d_grams.values())))
                score += overlap / norm_factor
            scored.append((opt["id"], score))
        scored.sort(key=lambda item: (-item[1], item[0]))
        return scored

    def decide(self, req: dict[str, Any]) -> dict[str, Any]:
        req = validate_request(req)
        r_hash = rubric_hash(req["rubric_id"], req["rubric"], req["options"], req["abstention_ids"])
        abs_set = set(req["abstention_ids"])
        non_abs = [o for o in req["options"] if o["id"] not in abs_set]
        abs_opts = [o for o in req["options"] if o["id"] in abs_set]
        if not non_abs:
            return self.readout_backend.decide(req)

        max_m = max(1, min(self.top_m, self.readout_backend.max_options - len(abs_opts)))
        ranked = (
            list(self.rerank_fn(req["input_text"], non_abs))
            if self.rerank_fn is not None
            else self._default_score_candidates(req["input_text"], non_abs)
        )
        ranked.sort(key=lambda item: (-float(item[1]), str(item[0])))

        if not ranked or float(ranked[0][1]) <= 0.0:
            return make_result(
                rubric_id=req["rubric_id"],
                choice=_pick_abstention(req["abstention_ids"]),
                backend=self.name,
                rubric_sha256=r_hash,
                candidates_considered=[],
                model_fingerprint=self.readout_backend._fingerprint,
            )

        opt_map = {o["id"]: o for o in non_abs}
        shortlist_ids = [oid for oid, _sc in ranked[:max_m] if oid in opt_map]
        sub_options = [opt_map[oid] for oid in shortlist_ids] + abs_opts
        sub_req = {
            **req,
            "options": sub_options,
            "backend_policy": "readout_1tok",
        }
        sub_res = self.readout_backend.decide(sub_req)
        return make_result(
            rubric_id=req["rubric_id"],
            choice=sub_res["choice"],
            backend=self.name,
            rubric_sha256=r_hash,
            top2_margin=sub_res.get("top2_margin"),
            candidates_considered=shortlist_ids,
            model_fingerprint=sub_res.get("model_fingerprint"),
        )


class EncoderStudentBackend:
    """CPU sequence-classifier student backend with manifest and SHA-256 weight verification."""

    name = "encoder_student"

    def __init__(
        self,
        student_dir: str | Path,
        *,
        infer_fn: Callable[[str, str, dict[str, Any]], str | tuple[str, float | None]] | None = None,
    ) -> None:
        self.root = Path(student_dir)
        manifest_path = self.root / "manifest.json"
        if not manifest_path.is_file():
            raise ValueError(f"student manifest not found in {self.root}")
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        decisions = self.manifest.get("decisions")
        if not isinstance(decisions, dict) or not decisions:
            raise ValueError("student manifest requires non-empty 'decisions' mapping")
        self.text_format = str(self.manifest.get("text_format", "nfkc-no-whitespace-v1"))
        self.max_tokens = int(self.manifest.get("max_tokens", DEFAULT_MAX_TOKENS))
        self.infer_fn = infer_fn
        self._loaded: dict[str, tuple[Any, Any, list[str]]] = {}

        for rubric_id, spec in decisions.items():
            sub_dir = self.root / str(spec.get("path", rubric_id))
            weights_file = sub_dir / str(spec.get("weights_file", "model.safetensors"))
            expected_sha = spec.get("weights_sha256")
            if not expected_sha:
                raise ValueError(f"student manifest gives no weights_sha256 for {rubric_id}")
            if not weights_file.is_file() or kv.sha256_file(weights_file) != expected_sha:
                raise ValueError(f"student weights checksum mismatch for {rubric_id}")

    def check_compatible(self, req: dict[str, Any]) -> tuple[bool, str | None]:
        spec = self.manifest["decisions"].get(req["rubric_id"])
        if spec is None:
            return False, f"rubric_id {req['rubric_id']!r} not in student manifest"
        req_ids = [o["id"] for o in req["options"]]
        if list(spec.get("options", [])) != req_ids:
            return False, f"student options mismatch for {req['rubric_id']!r}"
        return True, None

    def _prepare_input(self, text: str) -> str:
        if not text.strip():
            raise ValueError("encoder_student requires non-empty input_text")
        if self.text_format == "nfkc-no-whitespace-v1":
            return normalize_text(text, strip_whitespace=True)
        if self.text_format == "nfkc-v1":
            return normalize_text(text, strip_whitespace=False)
        raise ValueError(f"unsupported student text_format: {self.text_format!r}")

    def _run_torch(self, rubric_id: str, norm_text: str, spec: dict[str, Any]) -> tuple[str, float | None]:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        if rubric_id not in self._loaded:
            sub_dir = self.root / str(spec.get("path", rubric_id))
            tok = AutoTokenizer.from_pretrained(sub_dir, local_files_only=True, trust_remote_code=False)
            model = AutoModelForSequenceClassification.from_pretrained(
                sub_dir, local_files_only=True, trust_remote_code=False, use_safetensors=True
            ).eval()
            opts = list(spec["options"])
            if int(model.config.num_labels) != len(opts):
                raise ValueError(f"student label count mismatch for {rubric_id}")
            self._loaded[rubric_id] = (tok, model, opts)

        tok, model, opts = self._loaded[rubric_id]
        encoded = tok(norm_text, return_tensors="pt", truncation=False)
        if int(encoded["input_ids"].shape[1]) > self.max_tokens:
            raise ValueError(f"input longer than {self.max_tokens} tokens; not truncated")
        with torch.no_grad():
            logits = model(**encoded).logits[0]
            sorted_vals = torch.sort(logits, descending=True).values
            margin = float(sorted_vals[0] - sorted_vals[1]) if len(sorted_vals) > 1 else 0.0
            choice = opts[int(logits.argmax())]
        return choice, margin

    def decide(self, req: dict[str, Any]) -> dict[str, Any]:
        req = validate_request(req)
        ok, err = self.check_compatible(req)
        if not ok:
            raise ValueError(err or "incompatible encoder_student")
        spec = self.manifest["decisions"][req["rubric_id"]]
        norm_text = self._prepare_input(req["input_text"])
        if self.infer_fn is not None:
            out = self.infer_fn(req["rubric_id"], norm_text, spec)
            if isinstance(out, tuple):
                choice, margin = str(out[0]), (None if out[1] is None else float(out[1]))
            else:
                choice, margin = str(out), None
        else:
            choice, margin = self._run_torch(req["rubric_id"], norm_text, spec)
        if choice not in {o["id"] for o in req["options"]}:
            raise ValueError(f"encoder_student returned unknown option {choice!r}")
        r_hash = rubric_hash(req["rubric_id"], req["rubric"], req["options"], req["abstention_ids"])
        return make_result(
            rubric_id=req["rubric_id"],
            choice=choice,
            backend=self.name,
            rubric_sha256=r_hash,
            top2_margin=margin,
        )


class DecisionRouter:
    """Unified decision dispatcher selecting among rules, probe, readout_1tok, two_stage_readout, and encoder_student."""

    def __init__(
        self,
        *,
        rules_backend: RulesBackend | None = None,
        probe_backend: ProbeBackend | None = None,
        readout_backend: Readout1TokBackend | None = None,
        two_stage_backend: TwoStageReadoutBackend | None = None,
        student_backend: EncoderStudentBackend | None = None,
    ) -> None:
        self.rules_backend = rules_backend or RulesBackend()
        self.probe_backend = probe_backend
        self.readout_backend = readout_backend
        self.two_stage_backend = two_stage_backend or (
            TwoStageReadoutBackend(readout_backend) if readout_backend is not None else None
        )
        self.student_backend = student_backend

    def decide(self, req: dict[str, Any]) -> dict[str, Any]:
        req = validate_request(req)
        policy = req["backend_policy"]

        if policy == "rules":
            return self.rules_backend.decide(req)
        if policy == "probe":
            if self.probe_backend is None:
                raise ValueError("probe backend is not configured")
            return self.probe_backend.decide(req)
        if policy == "readout_1tok":
            if self.readout_backend is None:
                raise ValueError("readout_1tok backend is not configured")
            return self.readout_backend.decide(req)
        if policy == "two_stage_readout":
            if self.two_stage_backend is None:
                raise ValueError("two_stage_readout backend is not configured")
            return self.two_stage_backend.decide(req)
        if policy == "encoder_student":
            if self.student_backend is None:
                raise ValueError("encoder_student backend is not configured")
            return self.student_backend.decide(req)

        # policy == "auto"
        rule_hit = self.rules_backend.resolve(req)
        if rule_hit is not None:
            return rule_hit

        k = len(req["options"])
        if k <= MAX_READOUT_OPTIONS:
            if self.readout_backend is not None:
                return self.readout_backend.decide(req)
            if self.student_backend is not None and self.student_backend.check_compatible(req)[0]:
                return self.student_backend.decide(req)
            return self.rules_backend.decide(req)

        # K > MAX_READOUT_OPTIONS
        if self.student_backend is not None and self.student_backend.check_compatible(req)[0]:
            return self.student_backend.decide(req)
        if self.two_stage_backend is not None:
            return self.two_stage_backend.decide(req)
        raise ValueError(
            f"rubric {req['rubric_id']!r} has {k} options (> {MAX_READOUT_OPTIONS}) "
            "and requires encoder_student or two_stage_readout"
        )


def _load_spec_rubrics(spec_path: str | Path) -> list[dict[str, Any]]:
    raw = json.loads(Path(spec_path).read_text(encoding="utf-8"))
    if isinstance(raw, dict) and "rubrics" in raw:
        rubrics = raw["rubrics"]
    elif isinstance(raw, dict):
        rubrics = [raw]
    elif isinstance(raw, list):
        rubrics = raw
    else:
        raise ValueError("decision spec must be an object or list of rubric specs")
    if not isinstance(rubrics, list) or not rubrics:
        raise ValueError("decision spec requires at least one rubric")
    return rubrics


def inspect_spec(spec_path: str | Path, *, student_dir: str | Path | None = None) -> tuple[dict[str, Any], bool]:
    """Validate SPEC.json and produce a deterministic inspection report."""
    rubrics = _load_spec_rubrics(spec_path)
    student = EncoderStudentBackend(student_dir) if student_dir is not None else None
    rows: list[dict[str, Any]] = []
    all_ok = True

    for item in rubrics:
        req = validate_request({**item, "input_text": item.get("input_text", "probe")})
        r_hash = rubric_hash(req["rubric_id"], req["rubric"], req["options"], req["abstention_ids"])
        k = len(req["options"])
        student_ok: bool | None = None
        student_err: str | None = None
        if student is not None:
            student_ok, student_err = student.check_compatible(req)
            if not student_ok:
                all_ok = False
        if k <= MAX_READOUT_OPTIONS:
            rec = "readout_1tok"
        elif student_ok:
            rec = "encoder_student"
        else:
            rec = "two_stage_readout"
        rows.append(
            {
                "rubric_id": req["rubric_id"],
                "rubric_sha256": r_hash,
                "option_count": k,
                "abstention_ids": req["abstention_ids"],
                "recommended_backend": rec,
                "student_compatible": student_ok,
                "student_error": student_err,
            }
        )

    rep = {
        "schema": INSPECT_SCHEMA,
        "spec_sha256": kv.sha256_file(Path(spec_path)),
        "max_readout_options": MAX_READOUT_OPTIONS,
        "rubrics": rows,
        "verdict": "PASS" if all_ok else "FAIL",
    }
    return rep, all_ok


def inspect_cli(*argv: str) -> None:
    """Validate a decision spec, print deterministic rubric hashes and recommended backends."""
    if not argv:
        raise SystemExit(__doc__)
    p = argparse.ArgumentParser(prog="kestrom decision inspect", description=inspect_cli.__doc__)
    p.add_argument("spec", help="Decision rubric specification JSON")
    p.add_argument("--student", default=None, help="Optional encoder_student directory to verify compatibility")
    p.add_argument("--out", default=None, help="Optional deterministic JSON report output path")
    args = p.parse_args(argv)
    rep, ok = inspect_spec(args.spec, student_dir=args.student)
    text = json.dumps(rep, ensure_ascii=False, indent=1, sort_keys=True) + "\n"
    if args.out is not None:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text, encoding="utf-8")
    print(text, end="")
    if not ok:
        raise SystemExit(1)


def run_cli(*argv: str) -> None:
    """Run closed-choice classification over INPUTS.json and write deterministic OUT.jsonl."""
    if not argv:
        raise SystemExit(__doc__)
    p = argparse.ArgumentParser(prog="kestrom decision run", description=run_cli.__doc__)
    p.add_argument("spec", help="Decision rubric specification JSON")
    p.add_argument("inputs", help="JSON list of {id, text, rubric_id?, context?}")
    p.add_argument("out", help="Output JSONL path")
    p.add_argument("--model", default=None, help="Optional local MLX model directory for readout/probe")
    p.add_argument("--backend", default="auto", choices=("auto", *BACKENDS), help="Backend policy (default: auto)")
    p.add_argument("--student", default=None, help="Optional encoder_student directory")
    p.add_argument("--probe", default=None, help="Optional probe .npz path")
    p.add_argument("--probe-layer", type=int, default=None, help="Optional decoder layer index for probe")
    p.add_argument("--skill", default=None, help="Optional UTF-8 text file the readout reads before each rubric")
    args = p.parse_args(argv)
    skill = Path(args.skill).read_text(encoding="utf-8") if args.skill else None

    rubrics = {r["rubric_id"]: r for r in _load_spec_rubrics(args.spec)}
    default_rubric = next(iter(rubrics.values()))
    model = tok = None
    if args.model:
        from mlx_lm import load

        model, tok = load(args.model)  # once, for the readout and the probe both
    readout = Readout1TokBackend(model_dir=args.model, model=model, tok=tok) if args.model else None
    probe = ProbeBackend(args.probe, layer=args.probe_layer, model_dir=args.model, model=model, tok=tok) if args.probe else None
    student = EncoderStudentBackend(args.student) if args.student else None
    router = DecisionRouter(probe_backend=probe, readout_backend=readout, student_backend=student)

    entries = json.loads(Path(args.inputs).read_text(encoding="utf-8"))
    if not isinstance(entries, list):
        raise SystemExit("INPUTS.json must be a JSON list")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for entry in entries:
            rid = entry.get("rubric_id", default_rubric["rubric_id"])
            spec = rubrics.get(rid)
            if spec is None:
                raise SystemExit(f"unknown rubric_id {rid!r} in INPUTS.json")
            req = {
                **spec,
                "input_text": entry["text"],
                "context": entry.get("context", {}),
                "backend_policy": entry.get("backend_policy", args.backend),
                "skill": skill,
            }
            res = router.decide(req)
            row = {"id": entry.get("id"), **res}
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
