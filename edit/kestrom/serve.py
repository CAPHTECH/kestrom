"""OpenAI-compatible Knowledge Gateway server backed by kestrom.kb (Experimental).

Serves a local knowledge pack (`docs/`, `tables/`, `rules/`) in front of any OpenAI-compatible
local LLM backend (such as `llama-server` for GGUF or `mlx_lm.server`) with zero training:
  - Hybrid FTS5 + dense RRF retrieval, optional cross-encoder reranking, and post-retrieval graph
    resolution (`supersedes`, `exception_of`, `valid_from`/`valid_until`, `always_include`)
  - 3-band gating (`bypass` forwards requests unmodified; `soft`/`strong` mount resolved context)
  - 1-shot structured variable extraction + deterministic Fraction rule evaluation
  - Optional background file watcher (`--watch`) and live `/kb/reindex` endpoint

Command (Experimental):
  kestrom serve KB_DIR UPSTREAM_URL [--db DB_PATH] [--host HOST] [--port PORT] [--model NAME]
                [--embed-model MODEL] [--rerank-model MODEL] [--no-dense] [--watch]
                [--low F] [--high F] [--top-k N] [--no-calc] [--no-cache-prompt]
"""
from __future__ import annotations

import argparse
import http.server
import json
import re
import socketserver
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from . import kb

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 18000
DEFAULT_UPSTREAM_TIMEOUT = 300.0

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
                except json.JSONDecodeError:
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


def _build_search_query(messages: list[dict[str, Any]]) -> tuple[str, str]:
    user_msgs = [_message_text(m.get("content")).strip() for m in messages if m.get("role") == "user"]
    user_msgs = [u for u in user_msgs if u]
    if not user_msgs:
        return "", ""
    latest = user_msgs[-1]
    if len(user_msgs) >= 2 and len(latest) < 80:
        prev = user_msgs[-2][-180:]
        return latest, f"{prev}\n{latest}"
    return latest, latest


def _inject_context_messages(messages: list[dict[str, Any]], context_block: str, band: str) -> list[dict[str, Any]]:
    instruction = (
        "以下の社内・業務知識（[CORE] / [DOC] / [TABLE] / [RULE] / [VERIFIED_RULE_RESULT] / [MISSING_RULE_INPUTS]）を根拠として回答してください。\n"
        "- [VERIFIED_RULE_RESULT] がある場合は、その確定計算値と applied_clauses（適用条項）をそのまま使い、自分で暗算し直して値を変えないでください。\n"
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


class GatewayState:
    """Thread-safe shared state for the Knowledge Gateway server."""

    def __init__(
        self,
        kb_dir: str | Path,
        upstream_url: str,
        *,
        db_path: str | Path | None = None,
        model_name: str = "kestrom-kb",
        embed_model: str | None = None,
        rerank_model: str | None = None,
        use_dense: bool = True,
        low_threshold: float = kb.DEFAULT_LOW_THRESHOLD,
        high_threshold: float = kb.DEFAULT_HIGH_THRESHOLD,
        top_k: int = 5,
        enable_calc: bool = True,
        cache_prompt: bool = True,
        timeout: float = DEFAULT_UPSTREAM_TIMEOUT,
        embedder: kb.Embedder | None = None,
        reranker: kb.Reranker | None = None,
    ):
        self.kb_dir = Path(kb_dir).resolve()
        self.db_path = Path(db_path) if db_path else (self.kb_dir / ".kestrom_kb.sqlite")
        self.upstream_base = _normalize_upstream_base(upstream_url)
        self.model_name = model_name
        self.embed_model = embed_model
        self.rerank_model = rerank_model
        self.use_dense = use_dense and bool(embed_model)
        self.low_threshold = low_threshold
        self.high_threshold = high_threshold
        self.top_k = top_k
        self.enable_calc = enable_calc
        self.cache_prompt = cache_prompt
        self.timeout = timeout
        self.lock = threading.RLock()

        self.embedder = embedder if embedder is not None else (kb.Embedder(embed_model) if self.use_dense and embed_model else None)
        self.reranker = reranker if reranker is not None else (kb.Reranker(rerank_model) if rerank_model else None)
        self.last_index_report = self.reindex()
        self._last_snapshot = _snapshot_kb_dir(self.kb_dir)

    def reindex(self) -> dict[str, Any]:
        with self.lock:
            rep = kb.build_index(
                self.kb_dir,
                self.db_path,
                embed_model=self.embed_model,
                use_dense=self.use_dense,
                embedder=self.embedder,
            )
            self.last_index_report = rep
            self._last_snapshot = _snapshot_kb_dir(self.kb_dir)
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

    def extract_and_eval_rules(
        self,
        messages: list[dict[str, Any]],
        hits: list[dict[str, Any]],
        upstream_model: str | None = None,
    ) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        rule_hits = [h for h in hits if h.get("kind") == "rule" and isinstance(h.get("rule"), dict)]
        if not rule_hits:
            return results

        recent_turns = [
            f"{m.get('role')}: {_message_text(m.get('content'))}"
            for m in messages[-4:]
            if m.get("role") in ("user", "assistant")
        ]
        convo_text = "\n".join(recent_turns)

        for hit in rule_hits[:2]:
            rule = hit["rule"]
            inputs_spec = rule.get("inputs") or {}
            if not inputs_spec:
                continue
            schema_desc = {}
            for k, spec in inputs_spec.items():
                if isinstance(spec, dict):
                    schema_desc[k] = {
                        "type": spec.get("type", "any"),
                        "description": spec.get("description", ""),
                        "choices": spec.get("choices"),
                        "aliases": spec.get("aliases"),
                        "unit": spec.get("unit"),
                        "default": spec.get("default"),
                    }
            extract_prompt = (
                "Extract input values for the rule below from the conversation and return ONLY a single JSON object. "
                "Use null for any input not explicitly provided by the user. Do not invent or assume missing values.\n\n"
                f"Rule: {rule.get('title', rule.get('id'))}\n"
                f"Inputs schema:\n{json.dumps(schema_desc, ensure_ascii=False, indent=2)}\n\n"
                f"Conversation:\n{convo_text}\n\n"
                "JSON:"
            )
            req_payload: dict[str, Any] = {
                "messages": [{"role": "user", "content": extract_prompt}],
                "temperature": 0.0,
                "max_tokens": 512,
                "stream": False,
                "chat_template_kwargs": {"enable_thinking": False},
            }
            if upstream_model:
                req_payload["model"] = upstream_model
            status, _hdrs, raw = self.upstream_post_json("/v1/chat/completions", req_payload)
            if status >= 400:
                continue
            try:
                resp_obj = json.loads(raw.decode("utf-8"))
                msg_obj = resp_obj["choices"][0]["message"]
                content = msg_obj.get("content") or msg_obj.get("reasoning_content") or ""
            except (KeyError, IndexError, TypeError, json.JSONDecodeError, UnicodeDecodeError):
                continue
            extracted = _extract_first_json_obj(str(content))
            if extracted is None:
                continue
            eval_res = kb.eval_rule(rule, extracted)
            results.append(eval_res)
        return results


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

        def _read_json_body(self) -> dict[str, Any] | None:
            length = int(self.headers.get("Content-Length") or "0")
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                obj = json.loads(raw.decode("utf-8"))
                return obj if isinstance(obj, dict) else None
            except (json.JSONDecodeError, UnicodeDecodeError):
                return None

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path == "/health":
                docs = kb.list_kb_docs(state.db_path)
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "model": state.model_name,
                        "upstream": state.upstream_base,
                        "kb_dir": str(state.kb_dir),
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
                docs = kb.list_kb_docs(state.db_path)
                self._send_json(
                    200,
                    {
                        "kb_dir": str(state.kb_dir),
                        "db_path": str(state.db_path),
                        "last_index_report": state.last_index_report,
                        "documents": docs,
                    },
                )
                return
            self._send_json(404, {"error": f"unknown endpoint {path}"})

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            body = self._read_json_body()
            if body is None:
                self._send_json(400, {"error": "invalid JSON object body"})
                return

            if path == "/kb/reindex":
                rep = state.reindex()
                self._send_json(200, rep)
                return

            if path == "/kb/query":
                question = str(body.get("question") or "")
                as_of = body.get("as_of")
                res = state.query(question, as_of=as_of)
                self._send_json(200, res)
                return

            if path == "/v1/chat/completions":
                self._handle_chat_completions(body)
                return

            self._send_json(404, {"error": f"unknown endpoint {path}"})

        def _handle_chat_completions(self, payload: dict[str, Any]) -> None:
            messages = payload.get("messages")
            if not isinstance(messages, list):
                self._send_json(400, {"error": "messages must be a list"})
                return

            _latest, search_query = _build_search_query(messages)
            kb_res = state.query(search_query) if search_query else {
                "band": "bypass",
                "top_score": 0.0,
                "hits": [],
                "core_docs": [],
                "resolution_log": [],
            }
            band = kb_res["band"]
            doc_ids = [h["doc_id"] for h in kb_res.get("hits") or []]
            kb_headers = {
                "x-kestrom-kb-band": band,
                "x-kestrom-kb-docs": ",".join(doc_ids),
                "x-kestrom-kb-score": f"{kb_res.get('top_score', 0.0):.4f}",
            }

            if band == "bypass":
                forward_payload = dict(payload)
            else:
                rule_results: list[dict[str, Any]] = []
                if state.enable_calc:
                    rule_results = state.extract_and_eval_rules(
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

            if payload.get("stream"):
                self._proxy_stream("/v1/chat/completions", forward_payload, kb_headers)
                return

            status, up_hdrs, raw = state.upstream_post_json("/v1/chat/completions", forward_payload)
            ctype = up_hdrs.get("Content-Type") or up_hdrs.get("content-type") or "application/json; charset=utf-8"
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(raw)))
            for k, v in kb_headers.items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(raw)

        def _proxy_stream(self, path: str, payload: dict[str, Any], kb_headers: dict[str, str]) -> None:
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
                    while True:
                        line = resp.readline()
                        if not line:
                            break
                        self.wfile.write(line)
                        self.wfile.flush()
                    self.close_connection = True
            except urllib.error.HTTPError as e:
                raw = e.read()
                self.send_response(e.code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                for k, v in kb_headers.items():
                    self.send_header(k, v)
                self.end_headers()
                self.wfile.write(raw)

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
    handler = _make_handler(state)
    httpd = _ThreadingHTTPServer((host, port), handler)
    stop_event = threading.Event()

    if watch:
        def _watch_loop() -> None:
            while not stop_event.wait(watch_interval):
                try:
                    state.check_watch_and_reindex()
                except Exception:
                    pass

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
    p.add_argument("--embed-model", default=None, help="Dense embedding model (e.g. BAAI/bge-m3)")
    p.add_argument("--rerank-model", default=None, help="Cross-encoder reranker (e.g. BAAI/bge-reranker-v2-m3)")
    p.add_argument("--no-dense", action="store_true", help="Disable dense embeddings (FTS5 BM25 only)")
    p.add_argument("--watch", action="store_true", help="Watch KB_DIR for live incremental updates")
    p.add_argument("--low", type=float, default=kb.DEFAULT_LOW_THRESHOLD, help="Bypass threshold")
    p.add_argument("--high", type=float, default=kb.DEFAULT_HIGH_THRESHOLD, help="Strong hit threshold")
    p.add_argument("--top-k", type=int, default=5, help="Max primary documents per query")
    p.add_argument("--no-calc", action="store_true", help="Disable 1-shot rule variable extraction & deterministic eval")
    p.add_argument("--no-cache-prompt", action="store_true", help="Do not add cache_prompt=true for upstream llama-server")
    args = p.parse_args(argv)

    state = GatewayState(
        args.kb_dir,
        args.upstream_url,
        db_path=args.db,
        model_name=args.model,
        embed_model=args.embed_model,
        rerank_model=args.rerank_model,
        use_dense=not args.no_dense,
        low_threshold=args.low,
        high_threshold=args.high,
        top_k=args.top_k,
        enable_calc=not args.no_calc,
        cache_prompt=not args.no_cache_prompt,
    )
    httpd, thread, stop_event = start_server(state, host=args.host, port=args.port, watch=args.watch)
    print(
        json.dumps(
            {
                "status": "listening",
                "url": f"http://{args.host}:{httpd.server_address[1]}/v1",
                "upstream": state.upstream_base,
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
