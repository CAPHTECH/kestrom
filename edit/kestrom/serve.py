"""OpenAI-compatible Knowledge Gateway server backed by kestrom.kb (Experimental).

Serves a local knowledge pack (`docs/`, `tables/`, `rules/`) in front of any OpenAI-compatible
local LLM backend (verified with `llama-server` for GGUF; API-compatible endpoints such as
`mlx_lm.server` follow the same OpenAI contract, untested) with zero training:
  - Hybrid FTS5 + dense RRF retrieval, optional cross-encoder reranking, and post-retrieval graph
    resolution (`supersedes`, `exception_of`, `valid_from`/`valid_until`, `always_include`)
  - 3-band gating (`bypass` forwards parsed-equivalent request JSON unmodified except optional
    `--upstream-model` rewrite; `soft`/`strong` mount resolved context)
  - 1-shot structured variable extraction + deterministic Fraction rule evaluation with exact numeric grounding
  - Optional background file watcher (`--watch`), Host/Content-Type checks, Bearer auth, and opt-in `/kb/*` API

Command (Experimental):
  kestrom serve KB_DIR UPSTREAM_URL [--db DB_PATH] [--host HOST] [--port PORT] [--model NAME]
                [--upstream-model NAME] [--embed-model MODEL] [--rerank-model MODEL] [--no-dense]
                [--gate GATE.npz] [--gate-threshold F] [--sidecar CONFIG.json] [--watch] [--low F]
                [--high F] [--top-k N] [--no-calc] [--no-cache-prompt] [--no-chat-template-kwargs]
                [--enable-kb-api] [--api-key KEY] [--allowed-hosts CSV]
"""
from __future__ import annotations

import argparse
import hmac
import http.server
import json
import os
import re
import socketserver
import sys
import threading
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
import uuid
from fractions import Fraction
from pathlib import Path
from typing import Any

from . import kb, sidecar

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 18000
DEFAULT_UPSTREAM_TIMEOUT = 300.0
DEFAULT_MAX_BODY_BYTES = 2 * 1024 * 1024

_THINK_RE = re.compile(r"<think>.*?</think>", re.S)


def _normalize_upstream_base(url: str) -> str:
    u = url.strip().rstrip("/")
    if u.endswith("/v1"):
        u = u[:-3]
    return u


def _strip_think(text: str) -> str:
    return _THINK_RE.sub("", text).strip()


def _extract_first_json_obj(text: str) -> dict[str, Any] | None:
    cleaned = _strip_think(text)
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned.strip(), flags=re.I | re.S).strip()
    start = cleaned.find("{")
    if start < 0:
        return None
    depth = 0
    quote: str | None = None
    escape = False
    for idx in range(start, len(cleaned)):
        ch = cleaned[idx]
        if escape:
            escape = False
            continue
        if ch == "\\" and quote is not None:
            escape = True
            continue
        if ch == '"':
            quote = None if quote == '"' else '"'
            continue
        if quote is not None:
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                snippet = cleaned[start : idx + 1]
                try:
                    parsed = json.loads(snippet)
                    return parsed if isinstance(parsed, dict) else None
                except (json.JSONDecodeError, ValueError):
                    return None
    return None


def _snapshot_kb_dir(kb_dir: Path) -> tuple[tuple[str, int, int], ...]:
    items: list[tuple[str, int, int]] = []
    if not kb_dir.is_dir():
        return ()
    for p in sorted(kb_dir.rglob("*")):
        if not p.is_file() or kb._is_ignored(p, kb_dir):
            continue
        st = p.stat()
        items.append((p.relative_to(kb_dir).as_posix(), st.st_mtime_ns, st.st_size))
    return tuple(items)


def _message_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(parts)
    return str(content or "")


_TOPIC_SWITCH_RE = re.compile(r"(?:ところで|話は変わ|話が変わ|別件|別の質問|ちなみに)")


def _build_search_query(messages: list[dict[str, Any]]) -> tuple[str, str]:
    user_msgs = [_message_text(m.get("content")).strip() for m in messages if m.get("role") == "user"]
    user_msgs = [u for u in user_msgs if u]
    if not user_msgs:
        return "", ""
    latest = user_msgs[-1]
    if len(user_msgs) >= 2 and len(latest) < 80 and not _TOPIC_SWITCH_RE.search(latest):
        prev = user_msgs[-2][-180:]
        return latest, f"{prev} {latest}"
    return latest, latest


def _extract_user_numbers(norm_user: str) -> tuple[set[Fraction], set[Fraction]]:
    """Extract standalone exact Fractions from user text, separating calendar/date numbers."""
    general: set[Fraction] = set()
    date_only: set[Fraction] = set()
    num_re = re.compile(r"(?<![\d.])([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)(?![\d.])")
    for m in num_re.finditer(norm_user):
        raw_tok = m.group(1)
        before = norm_user[: m.start()].rstrip()
        after = norm_user[m.end() :].lstrip()
        # Ignore structural clause citations such as "第4条" or "第2項"
        if before.endswith("第") and after[:1] in ("条", "項", "章", "節", "版", "回", "号"):
            continue
        try:
            frac = kb._parse_fraction_str(raw_tok, "user")
        except kb.RuleError:
            continue
        is_calendar_year = len(raw_tok) == 4 and raw_tok.isdigit() and after.startswith("年")
        is_calendar_day = bool(re.search(r"\d+\s*年\s*$", before)) and after[:1] == "月"
        is_month_day = after[:1] == "月" and bool(re.match(r"月\s*\d+\s*日", after))
        if is_calendar_year or is_calendar_day or is_month_day:
            date_only.add(frac)
            continue
        general.add(frac)
        if after.startswith("万"):
            try:
                general.add(kb._check_fraction(frac * 10000))
            except kb.RuleError:
                pass
    return general, date_only


def _check_input_grounding(
    rule: dict[str, Any],
    extracted: dict[str, Any],
    eval_res: dict[str, Any],
    user_text: str,
) -> dict[str, str]:
    norm_user = unicodedata.normalize("NFKC", user_text).lower()
    compact_user = re.sub(r"[\s,、。]+", "", norm_user)
    user_nums, user_date_nums = _extract_user_numbers(norm_user)
    inputs_spec = rule.get("inputs") or {}
    norm_inputs = eval_res.get("inputs") or {}
    grounding: dict[str, str] = {}
    for k, val in norm_inputs.items():
        if extracted.get(k) is None:
            grounding[k] = "default"
            continue
        raw_val = extracted.get(k)
        spec = inputs_spec.get(k) if isinstance(inputs_spec.get(k), dict) else {}
        typ = str(spec.get("type") or "").lower()
        is_num = typ in ("int", "number") or (isinstance(val, (int, float)) and not isinstance(val, bool))
        matched = False
        if is_num:
            try:
                target_num = kb._parse_fraction_str(str(val), k)
                unit = str(spec.get("unit") or "").strip()
                allowed_nums = (user_nums | user_date_nums) if unit in ("年", "年度", "年間", "月", "日") else user_nums
                matched = target_num in allowed_nums
            except kb.RuleError:
                matched = False
        else:
            candidates = [str(raw_val), str(val)]
            for ak, av in (spec.get("aliases") or {}).items():
                if str(av) == str(val):
                    candidates.append(str(ak))
            for c in candidates:
                cn = unicodedata.normalize("NFKC", c).lower().strip()
                if not cn:
                    continue
                if re.fullmatch(r"[a-z0-9_.\-]+", cn):
                    if re.search(rf"(?<![a-z0-9_]){re.escape(cn)}(?![a-z0-9_])", norm_user):
                        matched = True
                        break
                else:
                    cn_compact = re.sub(r"[\s,]+", "", cn)
                    if cn_compact and cn_compact in compact_user:
                        matched = True
                        break
        if matched:
            grounding[k] = "user_literal"
            continue
        if "default" in spec:
            try:
                def_norm = kb._json_num(kb._coerce_input(k, spec["default"], spec))
                if isinstance(def_norm, bool) == isinstance(val, bool) and def_norm == val:
                    grounding[k] = "default"
                    continue
            except (kb.RuleError, TypeError, ValueError, OverflowError, ArithmeticError):
                pass
        grounding[k] = "unverified"
    return grounding


def _inject_context_messages(messages: list[dict[str, Any]], context_block: str, band: str) -> list[dict[str, Any]]:
    instruction = (
        "以下の社内・業務知識（[CORE] / [DOC] / [TABLE] / [RULE] / [RULE_CALC_RESULT] / [MISSING_RULE_INPUTS]）を根拠として回答してください。\n"
        "- [RULE_CALC_RESULT] がある場合は、input_grounding を確認し、すべて user_literal または default であればその確定計算値をそのまま使い、matched_clauses を適用条項、evaluated_clauses と trace で成立を確認した項目のみを適用割引・条件として回答してください（unverified の入力が含まれる場合は、その前提条件が正しいかユーザーへ確認を促してください）。\n"
        "- [MISSING_RULE_INPUTS] があり、かつユーザーが具体的な計算・判定を求めている場合は、推測せず不足している項目を丁寧に聞き返してください（ルール自体の説明を求められた場合は [RULE] を説明してください）。\n"
        "- [TABLE] や [DOC] の数値・条件・特例を正確に引用し、存在しない事実を補わないでください。"
    )
    if band == "soft":
        instruction += "\n- 参考候補のスコアが高くないため、質問と無関係な知識であれば無理に使わず通常の知識で回答してください。"
    kb_sys = f"{instruction}\n\n{context_block}"

    out = [dict(m) for m in messages]
    if out and out[0].get("role") == "system":
        orig = _message_text(out[0].get("content"))
        out[0]["content"] = f"{kb_sys}\n\n{orig}".strip()
    else:
        out.insert(0, {"role": "system", "content": kb_sys})
    return out


def _extract_host_name(host_header: str | None) -> str:
    if not host_header:
        return ""
    h = host_header.strip()
    if h.startswith("["):
        end = h.find("]")
        return h[1:end].lower() if end > 0 else h.lower()
    if ":" in h:
        return h.rsplit(":", 1)[0].lower()
    return h.lower()


def _encode_doc_ids_header(doc_ids: list[str]) -> str:
    return ",".join(urllib.parse.quote(str(did), safe="-._~") for did in doc_ids)


_CALC_STATUS_PRIORITY = {
    "ok": 5,
    "missing_inputs": 4,
    "rejected": 3,
    "error": 2,
    "extract_failed": 1,
    "none": 0,
}


def _public_input_spec(spec: dict[str, Any]) -> dict[str, Any]:
    out = {
        "type": spec.get("type", "any"),
        "description": spec.get("description", ""),
        "choices": spec.get("choices"),
        "aliases": spec.get("aliases"),
        "unit": spec.get("unit"),
    }
    item = spec.get("item") or spec.get("fields")
    if isinstance(item, dict) and str(spec.get("type") or "").lower() == "list":
        out["item"] = {
            fk: _public_input_spec(fv) for fk, fv in item.items() if isinstance(fv, dict)
        }
    return out


def _load_http_sidecar(config_path: str | Path) -> sidecar.SidecarRunner:
    p = Path(config_path)
    cfg = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError("sidecar config must be a JSON object")
    gate_cfg = cfg.get("gate") or {}
    if isinstance(gate_cfg, dict) and gate_cfg.get("mode") == "probe":
        raise ValueError("kestrom serve --sidecar supports CPU/HTTP-only backends (rules, encoder_student); gate.mode='probe' is unsupported")
    dec_cfg = cfg.get("decision") or {}
    if isinstance(dec_cfg, dict) and (dec_cfg.get("probe_file") or dec_cfg.get("model")):
        raise ValueError("kestrom serve --sidecar supports CPU/HTTP-only backends (rules, encoder_student); decision.probe_file/model are unsupported")
    has_student = bool(isinstance(dec_cfg, dict) and dec_cfg.get("student_dir"))
    checked_specs: list[tuple[Any, str]] = [
        (spec, (spec.get("backend_policy") or "auto") if isinstance(spec, dict) else "auto")
        for spec in (list(cfg.get("rubrics") or []) + list(cfg.get("post_rubrics") or []))
    ]
    if isinstance(gate_cfg, dict) and isinstance(gate_cfg.get("rubric"), dict):
        gr = gate_cfg["rubric"]
        checked_specs.append((gr, gr.get("backend_policy") or "rules"))
    for spec, pol in checked_specs:
        if not isinstance(spec, dict):
            continue
        if pol in ("probe", "readout_1tok", "two_stage_readout"):
            raise ValueError(
                f"kestrom serve --sidecar supports CPU/HTTP-only backends (rules, encoder_student); backend_policy={pol!r} is unsupported"
            )
        if pol == "encoder_student" and not has_student:
            raise ValueError("kestrom serve --sidecar requires decision.student_dir when backend_policy='encoder_student'")
        if pol == "auto" and isinstance(spec.get("options"), list) and len(spec["options"]) > sidecar.decision.MAX_READOUT_OPTIONS and not has_student:
            raise ValueError(
                f"rubric {spec.get('rubric_id')!r} has {len(spec['options'])} options (> {sidecar.decision.MAX_READOUT_OPTIONS}) "
                "and requires decision.student_dir under kestrom serve --sidecar"
            )
    runner = sidecar.SidecarRunner.from_config(p)
    sb = runner.decision_router.student_backend
    if sb is not None:
        sb_lock = threading.Lock()
        orig_run_torch = sb._run_torch

        def _locked_run_torch(*args: Any, **kwargs: Any) -> Any:
            with sb_lock:
                return orig_run_torch(*args, **kwargs)

        sb._run_torch = _locked_run_torch  # type: ignore[method-assign]
    return runner


class GatewayState:
    """Thread-safe shared state for the Knowledge Gateway server."""

    def __init__(
        self,
        kb_dir: str | Path,
        upstream_url: str,
        *,
        db_path: str | Path | None = None,
        model_name: str = "kestrom-kb",
        upstream_model: str | None = None,
        embed_model: str | None = None,
        rerank_model: str | None = None,
        use_dense: bool = True,
        gate_path: str | Path | None = None,
        gate_threshold: float | None = None,
        sidecar_config: str | Path | None = None,
        low_threshold: float = kb.DEFAULT_LOW_THRESHOLD,
        high_threshold: float = kb.DEFAULT_HIGH_THRESHOLD,
        top_k: int = 5,
        enable_calc: bool = True,
        cache_prompt: bool = True,
        use_chat_template_kwargs: bool = True,
        enable_kb_api: bool = False,
        api_key: str | None = None,
        allowed_hosts: set[str] | None = None,
        max_body_bytes: int = DEFAULT_MAX_BODY_BYTES,
        timeout: float = DEFAULT_UPSTREAM_TIMEOUT,
        embedder: kb.Embedder | None = None,
        reranker: kb.Reranker | None = None,
    ):
        self.kb_dir = Path(kb_dir).resolve()
        self.db_path = Path(db_path) if db_path else (self.kb_dir / ".kestrom_kb.sqlite")
        self.upstream_base = _normalize_upstream_base(upstream_url)
        self.model_name = model_name
        self.upstream_model = upstream_model
        self.embed_model = embed_model
        self.rerank_model = rerank_model
        self.use_dense = use_dense and bool(embed_model)
        self.gate = kb.GateModel.load(gate_path) if gate_path else None
        self.gate_threshold = gate_threshold
        self.sidecar_runner = _load_http_sidecar(sidecar_config) if sidecar_config else None
        if self.gate is not None and self.gate.use_emb:
            if not self.use_dense:
                raise ValueError("gate requires dense embeddings (--embed-model without --no-dense)")
            if self.gate.embed_model and self.embed_model and self.gate.embed_model != self.embed_model:
                raise ValueError(f"gate embed_model mismatch: {self.gate.embed_model!r} != {self.embed_model!r}")
        self.low_threshold = low_threshold
        self.high_threshold = high_threshold
        self.top_k = top_k
        self.enable_calc = enable_calc
        self.cache_prompt = cache_prompt
        self.use_chat_template_kwargs = use_chat_template_kwargs
        self.enable_kb_api = enable_kb_api
        self.api_key = api_key if api_key is not None else os.environ.get("KESTROM_SERVE_API_KEY")
        self.allowed_hosts = {h.lower() for h in (allowed_hosts or {"127.0.0.1", "localhost", "::1"})}
        self.max_body_bytes = max_body_bytes
        self.timeout = timeout
        self.lock = threading.RLock()
        self.last_watch_error: str | None = None

        self.embedder = embedder if embedder is not None else (kb.Embedder(embed_model) if self.use_dense and embed_model else None)
        self.reranker = reranker if reranker is not None else (kb.Reranker(rerank_model) if rerank_model else None)
        self.last_index_report = self.reindex()

    def reindex(self) -> dict[str, Any]:
        with self.lock:
            snap_before = _snapshot_kb_dir(self.kb_dir)
            rep = kb.build_index(
                self.kb_dir,
                self.db_path,
                embed_model=self.embed_model,
                use_dense=self.use_dense,
                embedder=self.embedder,
            )
            self.last_index_report = rep
            self._last_snapshot = snap_before
            self.last_watch_error = None
            return rep

    def check_watch_and_reindex(self) -> dict[str, Any] | None:
        snap = _snapshot_kb_dir(self.kb_dir)
        if snap != self._last_snapshot:
            return self.reindex()
        return None

    def query(self, question: str, *, as_of: str | None = None) -> dict[str, Any]:
        with self.lock:
            return kb.query_kb(
                self.db_path,
                question,
                top_k=self.top_k,
                as_of=as_of,
                embed_model=self.embed_model if self.use_dense else None,
                rerank_model=self.rerank_model,
                use_dense=self.use_dense,
                gate=self.gate,
                gate_threshold=self.gate_threshold,
                low_threshold=self.low_threshold,
                high_threshold=self.high_threshold,
                embedder=self.embedder,
                reranker=self.reranker,
            )

    def upstream_post_json(self, path: str, payload: dict[str, Any]) -> tuple[int, dict[str, str], bytes]:
        url = f"{self.upstream_base}{path}"
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return resp.status, dict(resp.headers.items()), resp.read()
        except urllib.error.HTTPError as e:
            return e.code, dict(e.headers.items()), e.read()

    def upstream_open_stream(self, path: str, payload: dict[str, Any]) -> Any:
        url = f"{self.upstream_base}{path}"
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        return urllib.request.urlopen(req, timeout=self.timeout)

    def _post_upstream_text(
        self,
        messages: list[dict[str, Any]],
        *,
        upstream_model: str | None = None,
        max_tokens: int = 512,
        allow_reasoning_fallback: bool = False,
    ) -> str | None:
        req_payload: dict[str, Any] = {
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "stream": False,
        }
        if self.use_chat_template_kwargs:
            req_payload["chat_template_kwargs"] = {"enable_thinking": False}
        if self.upstream_model or upstream_model:
            req_payload["model"] = self.upstream_model or upstream_model
        try:
            status, _hdrs, raw = self.upstream_post_json("/v1/chat/completions", req_payload)
        except (urllib.error.URLError, TimeoutError, OSError):
            return None
        if status >= 400:
            return None
        try:
            resp_obj = json.loads(raw.decode("utf-8"))
            msg_obj = resp_obj["choices"][0]["message"]
            content = msg_obj.get("content")
            if not content and allow_reasoning_fallback:
                content = msg_obj.get("reasoning_content")
            return str(content or "")
        except (KeyError, IndexError, TypeError, json.JSONDecodeError, UnicodeDecodeError):
            return None

    def run_sidecar(self, latest_user_text: str, *, upstream_model: str | None = None) -> dict[str, Any] | None:
        if self.sidecar_runner is None or not latest_user_text.strip():
            return None

        def generate_summary_fn(headline: str, facts: list[str], limitations: list[str]) -> str:
            msgs: list[dict[str, Any]] = []
            if self.sidecar_runner and self.sidecar_runner.skill_text:
                msgs.append({"role": "system", "content": self.sidecar_runner.skill_text})
            lim_block = ("\nLimitations:\n" + "\n".join(f"- {x}" for x in limitations)) if limitations else ""
            facts_block = "\n".join(f"- {x}" for x in facts)
            msgs.append(
                {
                    "role": "user",
                    "content": (
                        "Write a concise answer strictly grounded in the verified result below. "
                        "Do not introduce any numbers, dates, times, or units not present in the facts.\n\n"
                        f"Headline: {headline}\n"
                        f"Facts:\n{facts_block}{lim_block}"
                    ),
                }
            )
            txt = self._post_upstream_text(msgs, upstream_model=upstream_model, allow_reasoning_fallback=False)
            if txt is None:
                return ""
            return _THINK_RE.sub("", txt).strip()

        entry = {"text": latest_user_text}
        try:
            active, gate_trace = self.sidecar_runner.should_activate(entry)
        except Exception as e:
            print(
                f"[kestrom serve --sidecar] activation error (falling back to KB): {type(e).__name__}: {e}",
                file=sys.stderr,
                flush=True,
            )
            return None
        if not active:
            return None
        try:
            res = self.sidecar_runner.run(
                entry,
                generate_summary_fn=generate_summary_fn,
                prechecked_gate=(active, gate_trace),
            )
        except Exception as e:
            print(
                f"[kestrom serve --sidecar] execution error: {type(e).__name__}: {e}",
                file=sys.stderr,
                flush=True,
            )
            return {
                "activated": True,
                "http_error": True,
                "error": "sidecar execution failed",
                "sidecar": {
                    "status": "error",
                    "phase_reached": 1,
                    "numeric_guard_passed": None,
                    "fallback_used": False,
                },
            }
        return res if res.get("activated") else None

    def extract_and_eval_rules(
        self,
        messages: list[dict[str, Any]],
        hits: list[dict[str, Any]],
        upstream_model: str | None = None,
    ) -> tuple[list[dict[str, Any]], str]:
        results: list[dict[str, Any]] = []
        rule_hits = [h for h in hits if h.get("kind") == "rule" and isinstance(h.get("rule"), dict)]
        if not rule_hits:
            return results, "none"

        user_turns = [_message_text(m.get("content")) for m in messages[-6:] if m.get("role") == "user"]
        user_only_text = "\n".join(t for t in user_turns if t.strip())
        calc_status = "none"

        def _update_status(cand: str) -> None:
            nonlocal calc_status
            if _CALC_STATUS_PRIORITY.get(cand, 0) > _CALC_STATUS_PRIORITY.get(calc_status, 0):
                calc_status = cand

        for hit in rule_hits[:2]:
            rule = hit["rule"]
            inputs_spec = rule.get("inputs") or {}
            if not inputs_spec:
                continue
            schema_desc = {
                k: _public_input_spec(spec)
                for k, spec in inputs_spec.items()
                if isinstance(spec, dict)
            }
            extract_prompt = (
                "Extract input values for the rule below strictly from the user messages and return ONLY a single JSON object. "
                "Use null for any input not explicitly provided by the user. Do not invent or assume missing values.\n\n"
                f"Rule: {rule.get('title', rule.get('id'))}\n"
                f"Inputs schema:\n{json.dumps(schema_desc, ensure_ascii=False, indent=2)}\n\n"
                f"User messages:\n{user_only_text}\n\n"
                "JSON:"
            )
            content = self._post_upstream_text(
                [{"role": "user", "content": extract_prompt}],
                upstream_model=upstream_model,
                allow_reasoning_fallback=True,
            )
            if content is None:
                _update_status("extract_failed")
                continue
            extracted = _extract_first_json_obj(content)
            if extracted is None:
                _update_status("extract_failed")
                continue
            eval_res = kb.eval_rule(rule, extracted)
            if eval_res.get("status") == "ok":
                eval_res["grounding"] = _check_input_grounding(rule, extracted, eval_res, user_only_text)
            st = str(eval_res.get("status") or "error")
            _update_status(st)
            results.append(eval_res)
            if st == "ok":
                break
        return results, calc_status


def _make_handler(state: GatewayState) -> type[http.server.BaseHTTPRequestHandler]:
    class KBHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, code: int, obj: Any, extra_headers: dict[str, str] | None = None) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(raw)

        def _check_request_security(self, *, require_json: bool = False, check_auth: bool = True) -> bool:
            host = _extract_host_name(self.headers.get("Host"))
            if not host or (host not in state.allowed_hosts and "*" not in state.allowed_hosts):
                self._send_json(403, {"error": f"disallowed Host header: {host!r}"})
                return False
            if check_auth and state.api_key:
                auth = self.headers.get("Authorization") or ""
                prefix = "Bearer "
                if not auth.startswith(prefix) or not hmac.compare_digest(auth[len(prefix) :], state.api_key):
                    self._send_json(401, {"error": "unauthorized"})
                    return False
            if require_json:
                ctype = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
                if ctype != "application/json":
                    self._send_json(415, {"error": "Content-Type must be application/json"})
                    return False
            return True

        def _read_json_body(self) -> tuple[dict[str, Any] | None, int, str]:
            raw_len = self.headers.get("Content-Length")
            if raw_len is None:
                length = 0
            else:
                try:
                    length = int(raw_len.strip())
                except ValueError:
                    return None, 400, "invalid Content-Length"
            if length < 0:
                return None, 400, "negative Content-Length"
            if length > state.max_body_bytes:
                return None, 413, f"request body exceeds {state.max_body_bytes} bytes"
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                obj = json.loads(raw.decode("utf-8"))
            except (json.JSONDecodeError, UnicodeDecodeError):
                return None, 400, "invalid JSON body"
            if not isinstance(obj, dict):
                return None, 400, "JSON body must be an object"
            return obj, 200, ""

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if not self._check_request_security(require_json=False, check_auth=(path != "/health")):
                return
            if path == "/health":
                docs = kb.list_kb_docs(state.db_path)
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "model": state.model_name,
                        "total_docs": len(docs),
                    },
                )
                return
            if path == "/v1/models":
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": state.model_name,
                                "object": "model",
                                "owned_by": "kestrom",
                            }
                        ],
                    },
                )
                return
            if path == "/kb/status":
                if not state.enable_kb_api:
                    self._send_json(404, {"error": f"unknown endpoint {path}"})
                    return
                docs = kb.list_kb_docs(state.db_path)
                self._send_json(
                    200,
                    {
                        "last_index_report": state.last_index_report,
                        "last_watch_error": state.last_watch_error,
                        "documents": docs,
                    },
                )
                return
            self._send_json(404, {"error": f"unknown endpoint {path}"})

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            if not self._check_request_security(require_json=True, check_auth=True):
                return
            body, code, err = self._read_json_body()
            if body is None:
                self._send_json(code, {"error": err})
                return

            if path == "/kb/reindex":
                if not state.enable_kb_api:
                    self._send_json(404, {"error": f"unknown endpoint {path}"})
                    return
                try:
                    rep = state.reindex()
                except Exception as e:
                    self._send_json(500, {"error": f"reindex failed: {e}"})
                    return
                self._send_json(200, rep)
                return

            if path == "/kb/query":
                if not state.enable_kb_api:
                    self._send_json(404, {"error": f"unknown endpoint {path}"})
                    return
                question = body.get("question")
                if not isinstance(question, str):
                    self._send_json(400, {"error": "question must be a string"})
                    return
                as_of = body.get("as_of")
                try:
                    res = state.query(question, as_of=as_of)
                except ValueError as e:
                    self._send_json(400, {"error": str(e)})
                    return
                self._send_json(200, res)
                return

            if path == "/v1/chat/completions":
                self._handle_chat_completions(body)
                return

            self._send_json(404, {"error": f"unknown endpoint {path}"})

        def _handle_chat_completions(self, payload: dict[str, Any]) -> None:
            messages = payload.get("messages")
            if not isinstance(messages, list) or not messages or not all(isinstance(m, dict) for m in messages):
                self._send_json(400, {"error": "messages must be a non-empty list of objects"})
                return

            latest_user, search_query = _build_search_query(messages)
            sc_res = state.run_sidecar(latest_user, upstream_model=payload.get("model"))
            if sc_res is not None:
                sc_meta = sc_res.get("sidecar") or {}
                sc_status = str(sc_meta.get("status") or "ok")
                phase_reached = sc_meta.get("phase_reached")
                sc_result = sc_meta.get("sidecar_result") if isinstance(sc_meta.get("sidecar_result"), dict) else {}
                final_text = str(sc_res.get("text") or "")
                if sc_res.get("http_error") or phase_reached == 1 or sc_status == "error" or sc_result.get("summarize") is False:
                    guard_hdr = "none"
                elif sc_meta.get("fallback_used"):
                    guard_hdr = "fallback"
                elif sc_meta.get("numeric_guard_passed"):
                    guard_hdr = "pass"
                else:
                    guard_hdr = "none"
                sc_headers = {
                    "x-kestrom-kb-band": "sidecar",
                    "x-kestrom-kb-docs": "",
                    "x-kestrom-kb-score": "0.0000",
                    "x-kestrom-kb-calc": "sidecar",
                    "x-kestrom-sidecar": sc_status,
                    "x-kestrom-sidecar-guard": guard_hdr,
                }
                if sc_res.get("http_error"):
                    self._send_json(502, {"error": str(sc_res.get("error") or "sidecar execution failed")}, extra_headers=sc_headers)
                    return
                cid = f"chatcmpl-{uuid.uuid4().hex}"
                created = int(time.time())
                if payload.get("stream"):
                    c1 = {
                        "id": cid,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": state.model_name,
                        "choices": [{"index": 0, "delta": {"role": "assistant", "content": final_text}, "finish_reason": None}],
                    }
                    c2 = {
                        "id": cid,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": state.model_name,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    }
                    sse = (
                        f"data: {json.dumps(c1, ensure_ascii=False)}\n\n"
                        f"data: {json.dumps(c2, ensure_ascii=False)}\n\n"
                        "data: [DONE]\n\n"
                    ).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self.send_header("Content-Length", str(len(sse)))
                    for k, v in sc_headers.items():
                        self.send_header(k, v)
                    self.end_headers()
                    self.wfile.write(sse)
                    self.close_connection = True
                    return
                completion_obj = {
                    "id": cid,
                    "object": "chat.completion",
                    "created": created,
                    "model": state.model_name,
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": final_text}, "finish_reason": "stop"}],
                }
                self._send_json(200, completion_obj, extra_headers=sc_headers)
                return

            kb_res = (
                state.query(search_query)
                if search_query
                else {
                    "band": "bypass",
                    "top_score": 0.0,
                    "hits": [],
                    "core_docs": [],
                    "resolution_log": [],
                }
            )
            band = kb_res["band"]
            doc_ids = [h["doc_id"] for h in kb_res.get("hits") or []]
            calc_status = "none"

            if band == "bypass":
                forward_payload = dict(payload)
            else:
                rule_results: list[dict[str, Any]] = []
                if state.enable_calc:
                    rule_results, calc_status = state.extract_and_eval_rules(
                        messages,
                        kb_res.get("hits") or [],
                        upstream_model=payload.get("model"),
                    )
                ctx_block = kb.format_context(kb_res, rule_results=rule_results)
                forward_payload = dict(payload)
                if ctx_block:
                    forward_payload["messages"] = _inject_context_messages(messages, ctx_block, band)
                if state.cache_prompt and "cache_prompt" not in forward_payload:
                    forward_payload["cache_prompt"] = True

            if state.upstream_model:
                forward_payload["model"] = state.upstream_model

            kb_headers = {
                "x-kestrom-kb-band": band,
                "x-kestrom-kb-docs": _encode_doc_ids_header(doc_ids),
                "x-kestrom-kb-score": f"{kb_res.get('top_score', 0.0):.4f}",
                "x-kestrom-kb-calc": calc_status,
            }
            if kb_res.get("gate_score") is not None:
                kb_headers["x-kestrom-kb-gate"] = f"{kb_res['gate_score']:.4f}"

            if payload.get("stream"):
                self._proxy_stream("/v1/chat/completions", forward_payload, kb_headers)
                return

            try:
                status, up_hdrs, raw = state.upstream_post_json("/v1/chat/completions", forward_payload)
            except (urllib.error.URLError, TimeoutError, OSError) as e:
                self._send_json(502, {"error": f"upstream unavailable: {e}"}, extra_headers=kb_headers)
                return

            ctype = up_hdrs.get("Content-Type") or up_hdrs.get("content-type") or "application/json; charset=utf-8"
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(raw)))
            for k, v in kb_headers.items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(raw)

        def _proxy_stream(self, path: str, payload: dict[str, Any], kb_headers: dict[str, str]) -> None:
            headers_sent = False
            try:
                with state.upstream_open_stream(path, payload) as resp:
                    self.send_response(resp.status)
                    ctype = resp.headers.get("Content-Type") or "text/event-stream; charset=utf-8"
                    self.send_header("Content-Type", ctype)
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    for k, v in kb_headers.items():
                        self.send_header(k, v)
                    self.end_headers()
                    headers_sent = True
                    while True:
                        line = resp.readline()
                        if not line:
                            break
                        self.wfile.write(line)
                        self.wfile.flush()
                    self.close_connection = True
            except urllib.error.HTTPError as e:
                if headers_sent:
                    self.close_connection = True
                    return
                raw = e.read()
                self.send_response(e.code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                for k, v in kb_headers.items():
                    self.send_header(k, v)
                self.end_headers()
                self.wfile.write(raw)
            except (urllib.error.URLError, TimeoutError, OSError) as e:
                if headers_sent:
                    self.close_connection = True
                    return
                self._send_json(502, {"error": f"upstream unavailable: {e}"}, extra_headers=kb_headers)

    return KBHandler


class _ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def start_server(
    state: GatewayState,
    *,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    watch: bool = False,
    watch_interval: float = 2.0,
) -> tuple[_ThreadingHTTPServer, threading.Thread, threading.Event]:
    """Start the OpenAI-compatible gateway HTTP server in a background thread."""
    if host not in ("0.0.0.0", "::"):
        state.allowed_hosts.add(host.lower())
    handler = _make_handler(state)
    httpd = _ThreadingHTTPServer((host, port), handler)
    stop_event = threading.Event()

    if watch:
        def _watch_loop() -> None:
            last_logged_err: str | None = None
            while not stop_event.wait(watch_interval):
                try:
                    state.check_watch_and_reindex()
                    if state.last_watch_error is None:
                        last_logged_err = None
                except Exception as e:
                    err = f"{type(e).__name__}: {e}"
                    state.last_watch_error = err
                    if err != last_logged_err:
                        last_logged_err = err
                        print(f"[kestrom serve --watch] reindex error: {err}", file=sys.stderr, flush=True)

        threading.Thread(target=_watch_loop, daemon=True, name="kestrom-kb-watch").start()

    thread = threading.Thread(target=httpd.serve_forever, daemon=True, name="kestrom-serve")
    thread.start()
    return httpd, thread, stop_event


def serve_cli(*argv: str) -> None:
    """Run the OpenAI-compatible Knowledge Gateway server."""
    if not argv:
        raise SystemExit(__doc__)
    p = argparse.ArgumentParser(prog="kestrom serve", description=serve_cli.__doc__)
    p.add_argument("kb_dir", help="Knowledge pack directory")
    p.add_argument("upstream_url", help="Upstream OpenAI-compatible base URL (e.g. http://127.0.0.1:18080)")
    p.add_argument("--db", default=None, help="SQLite index path (default: KB_DIR/.kestrom_kb.sqlite)")
    p.add_argument("--host", default=DEFAULT_HOST, help=f"Bind host (default: {DEFAULT_HOST})")
    p.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"Bind port (default: {DEFAULT_PORT})")
    p.add_argument("--model", default="kestrom-kb", help="Advertised OpenAI model id")
    p.add_argument("--upstream-model", default=None, help="Model id sent to upstream (default: forward client's model)")
    p.add_argument("--embed-model", default=None, help="Dense embedding model (e.g. BAAI/bge-m3)")
    p.add_argument("--rerank-model", default=None, help="Cross-encoder reranker (e.g. BAAI/bge-reranker-v2-m3)")
    p.add_argument("--no-dense", action="store_true", help="Disable dense embeddings (FTS5 BM25 only)")
    p.add_argument("--gate", default=None, help="Optional .npz abstention gate before cross-encoder reranking")
    p.add_argument("--gate-threshold", type=float, default=None, help="Override decision threshold for --gate")
    p.add_argument(
        "--sidecar",
        default=None,
        help="Optional kestrom.sidecar.config.v1 JSON path for external deterministic engines (trusted config; CPU/HTTP-only backends)",
    )
    p.add_argument("--watch", action="store_true", help="Watch KB_DIR for live incremental updates")
    p.add_argument("--low", type=float, default=kb.DEFAULT_LOW_THRESHOLD, help="Bypass threshold")
    p.add_argument("--high", type=float, default=kb.DEFAULT_HIGH_THRESHOLD, help="Strong hit threshold")
    p.add_argument("--top-k", type=int, default=5, help="Max primary documents per query")
    p.add_argument("--no-calc", action="store_true", help="Disable 1-shot rule variable extraction & deterministic eval")
    p.add_argument("--no-cache-prompt", action="store_true", help="Do not add cache_prompt=true for upstream llama-server")
    p.add_argument("--no-chat-template-kwargs", action="store_true", help="Do not send chat_template_kwargs on extraction")
    p.add_argument("--enable-kb-api", action="store_true", help="Enable /kb/status, /kb/query, and /kb/reindex endpoints")
    p.add_argument("--api-key", default=None, help="Optional Bearer token (or KESTROM_SERVE_API_KEY env var)")
    p.add_argument("--allowed-hosts", default="", help="Comma-separated additional Host headers to allow")
    args = p.parse_args(argv)

    extra_hosts = {h.strip().lower() for h in args.allowed_hosts.split(",") if h.strip()}
    allowed = {"127.0.0.1", "localhost", "::1", *extra_hosts}
    if args.host not in ("0.0.0.0", "::"):
        allowed.add(args.host.lower())

    effective_key = args.api_key if args.api_key is not None else os.environ.get("KESTROM_SERVE_API_KEY")
    if args.host in ("0.0.0.0", "::") and not effective_key:
        print(
            "[kestrom serve] warning: binding to all interfaces without --api-key / KESTROM_SERVE_API_KEY",
            file=sys.stderr,
            flush=True,
        )

    state = GatewayState(
        args.kb_dir,
        args.upstream_url,
        db_path=args.db,
        model_name=args.model,
        upstream_model=args.upstream_model,
        embed_model=args.embed_model,
        rerank_model=args.rerank_model,
        use_dense=not args.no_dense,
        gate_path=args.gate,
        gate_threshold=args.gate_threshold,
        sidecar_config=args.sidecar,
        low_threshold=args.low,
        high_threshold=args.high,
        top_k=args.top_k,
        enable_calc=not args.no_calc,
        cache_prompt=not args.no_cache_prompt,
        use_chat_template_kwargs=not args.no_chat_template_kwargs,
        enable_kb_api=args.enable_kb_api,
        api_key=args.api_key,
        allowed_hosts=allowed,
    )
    httpd, thread, stop_event = start_server(state, host=args.host, port=args.port, watch=args.watch)
    print(
        json.dumps(
            {
                "status": "listening",
                "url": f"http://{args.host}:{httpd.server_address[1]}/v1",
                "upstream": state.upstream_base,
                "enable_kb_api": state.enable_kb_api,
                "index": state.last_index_report,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    try:
        while thread.is_alive():
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        stop_event.set()
        httpd.shutdown()
        httpd.server_close()
