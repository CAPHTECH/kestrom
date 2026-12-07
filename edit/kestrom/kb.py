"""Zero-training knowledge pack indexing, hybrid retrieval, graph resolution & rule evaluation (Experimental).

Indexes markdown/text documents, CSV/TSV/JSON tables, and structured YAML/JSON rules into a single
SQLite database with incremental SHA-256 updates, CJK+word FTS5 BM25, optional dense embeddings,
optional cross-encoder reranking, deterministic post-retrieval graph resolution (`supersedes`,
`exception_of`, `valid_from`, `valid_until`, `always_include`), 3-band gating, and exact
Fraction-based rule evaluation.

Commands (Experimental):
  kestrom kb index KB_DIR DB_PATH [--embed-model MODEL] [--no-dense]
      build or incrementally update the SQLite knowledge index from KB_DIR
  kestrom kb query DB_PATH QUESTION [--top-k N] [--as-of DATE] [--embed-model MODEL] [--rerank-model MODEL] [--gate GATE.npz] [--gate-threshold F] [--low F] [--high F]
      query the knowledge index with hybrid retrieval, post-retrieval graph resolution, and 3-band gating
  kestrom kb eval-rule RULE_FILE ARGS_JSON
      evaluate a structured rule file deterministically using exact Fraction arithmetic
  kestrom kb train-gate DB_PATH TRAIN.json OUT.npz [--embed-model MODEL] [--no-dense] [--threshold F] [--l2 F] [--lr F] [--steps N]
      fit a tiny linear abstention gate (dense query embedding + scalar retrieval features) into a pickle-free .npz
"""
from __future__ import annotations

import argparse
import ast
import csv
import datetime as dt
import hashlib
import json
import math
import re
import sqlite3
import time
import unicodedata
from pathlib import Path
from typing import Any, Sequence

import numpy as np

SCHEMA_VERSION = "1"
GATE_FORMAT_VERSION = "kestrom_kb_gate_v1"
RRF_K = 60
RETRIEVE_DEPTH = 50
RERANK_POOL = 30
DEFAULT_LOW_THRESHOLD = 0.15
DEFAULT_HIGH_THRESHOLD = 0.45
DEFAULT_GATE_THRESHOLD = 0.5
MAX_EXCEPTIONS_PER_DOC = 3

SUPPORTED_DOC_EXTS = {".md", ".txt"}
SUPPORTED_TABLE_EXTS = {".csv", ".tsv"}
SUPPORTED_STRUCT_EXTS = {".yaml", ".yml", ".json"}
RULE_SUFFIXES = (".rule.yaml", ".rule.yml", ".rule.json")

_WORD_RE = re.compile(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*")
_CJK_RUN_RE = re.compile(r"[\u3040-\u309f\u30a0-\u30ff\u4e00-\u9fffー々〆ヶ]+")
_HEADING_RE = re.compile(r"^\s{0,3}(#{1,6})\s+(.+?)\s*$")
_FRONTMATTER_RE = re.compile(r"\A---[ \t]*\r?\n(.*?)\r?\n---[ \t]*(?:\r?\n|\Z)", re.S)

_ALLOWED_FUNCS = {
    "floor": 1,
    "ceil": 1,
    "trunc": 1,
    "round_down": 2,
    "round_up": 2,
    "min": None,
    "max": None,
    "abs": 1,
    "reject": 1,
    "sum": 2,
}


class RuleError(Exception):
    """Raised when a structured rule expression or schema is invalid."""


class Rejected(RuleError):
    """Raised when a rule explicitly rejects a case via reject(reason)."""


# ---------- YAML / Frontmatter Helpers ----------


def _parse_scalar(val: str) -> Any:
    s = val.strip()
    if s in ("", "null", "Null", "NULL", "~"):
        return None
    if s in ("true", "True", "TRUE"):
        return True
    if s in ("false", "False", "FALSE"):
        return False
    if (s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")):
        inner = s[1:-1]
        if s.startswith('"'):
            inner = inner.replace('\\"', '"').replace("\\n", "\n").replace("\\\\", "\\")
        return inner
    if s.startswith("[") and s.endswith("]"):
        inner = s[1:-1].strip()
        if not inner:
            return []
        return [_parse_scalar(part) for part in _split_inline_csv(inner)]
    if s.startswith("{") and s.endswith("}"):
        inner = s[1:-1].strip()
        if not inner:
            return {}
        out: dict[str, Any] = {}
        for part in _split_inline_csv(inner):
            if ":" in part:
                k, _, v = part.partition(":")
                out[str(_parse_scalar(k.strip()))] = _parse_scalar(v)
        return out
    if re.fullmatch(r"[+-]?\d+", s):
        return int(s)
    if re.fullmatch(r"[+-]?\d+\.\d+(?:[eE][+-]?\d+)?", s):
        return float(s)
    return s


def _split_inline_csv(text: str) -> list[str]:
    parts: list[str] = []
    cur: list[str] = []
    quote: str | None = None
    depth = 0
    for ch in text:
        if quote:
            cur.append(ch)
            if ch == quote:
                quote = None
            continue
        if ch in ('"', "'"):
            quote = ch
            cur.append(ch)
        elif ch in ("[", "{"):
            depth += 1
            cur.append(ch)
        elif ch in ("]", "}"):
            depth = max(0, depth - 1)
            cur.append(ch)
        elif ch == "," and depth == 0:
            parts.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    tail = "".join(cur).strip()
    if tail:
        parts.append(tail)
    return parts


def _strip_yaml_comment(line: str) -> str:
    quote: str | None = None
    for i, ch in enumerate(line):
        if quote:
            if ch == quote and (i == 0 or line[i - 1] != "\\"):
                quote = None
            continue
        if ch in ('"', "'"):
            quote = ch
        elif ch == "#" and (i == 0 or line[i - 1].isspace()):
            return line[:i].rstrip()
    return line.rstrip()


def _fallback_yaml_load(text: str) -> Any:
    """Minimal indentation-based YAML subset parser for NumPy-only CI without PyYAML."""
    raw_lines = []
    for ln in text.splitlines():
        cleaned = _strip_yaml_comment(ln)
        if cleaned.strip():
            indent = len(cleaned) - len(cleaned.lstrip(" "))
            raw_lines.append((indent, cleaned.lstrip(" ")))
    if not raw_lines:
        return {}

    def parse_block(idx: int, min_indent: int) -> tuple[Any, int]:
        indent, content = raw_lines[idx]
        if content.startswith("- "):
            items: list[Any] = []
            while idx < len(raw_lines) and raw_lines[idx][0] == indent and raw_lines[idx][1].startswith("- "):
                rest = raw_lines[idx][1][2:].strip()
                idx += 1
                if not rest:
                    if idx < len(raw_lines) and raw_lines[idx][0] > indent:
                        val, idx = parse_block(idx, indent + 1)
                        items.append(val)
                    else:
                        items.append(None)
                elif ":" in rest and not (rest.startswith('"') or rest.startswith("'") or rest.startswith("{") or rest.startswith("[")):
                    k, _, v = rest.partition(":")
                    obj: dict[str, Any] = {}
                    v_s = v.strip()
                    if v_s:
                        obj[str(_parse_scalar(k.strip()))] = _parse_scalar(v_s)
                    elif idx < len(raw_lines) and raw_lines[idx][0] > indent + 1:
                        sub, idx = parse_block(idx, indent + 2)
                        obj[str(_parse_scalar(k.strip()))] = sub
                    else:
                        obj[str(_parse_scalar(k.strip()))] = None
                    while idx < len(raw_lines) and raw_lines[idx][0] > indent and not raw_lines[idx][1].startswith("- "):
                        sub_i, sub_c = raw_lines[idx]
                        if ":" not in sub_c:
                            break
                        sk, _, sv = sub_c.partition(":")
                        idx += 1
                        sv_s = sv.strip()
                        if sv_s:
                            obj[str(_parse_scalar(sk.strip()))] = _parse_scalar(sv_s)
                        elif idx < len(raw_lines) and raw_lines[idx][0] > sub_i:
                            sub, idx = parse_block(idx, sub_i + 1)
                            obj[str(_parse_scalar(sk.strip()))] = sub
                        else:
                            obj[str(_parse_scalar(sk.strip()))] = None
                    items.append(obj)
                else:
                    items.append(_parse_scalar(rest))
            return items, idx

        mapping: dict[str, Any] = {}
        while idx < len(raw_lines) and raw_lines[idx][0] == indent and not raw_lines[idx][1].startswith("- "):
            _, line_c = raw_lines[idx]
            if ":" not in line_c:
                idx += 1
                continue
            k, _, v = line_c.partition(":")
            key = str(_parse_scalar(k.strip()))
            idx += 1
            v_s = v.strip()
            if v_s:
                if v_s in ("|", "|-", "|+", ">", ">-", ">+") or v_s.startswith("&") or v_s.startswith("*"):
                    raise ValueError(f"unsupported YAML syntax in fallback parser: {v_s!r}; install pyyaml")
                mapping[key] = _parse_scalar(v_s)
            elif idx < len(raw_lines) and raw_lines[idx][0] > indent:
                sub, idx = parse_block(idx, indent + 1)
                mapping[key] = sub
            elif idx < len(raw_lines) and raw_lines[idx][0] == indent and raw_lines[idx][1].startswith("- "):
                sub, idx = parse_block(idx, indent)
                mapping[key] = sub
            else:
                mapping[key] = None
        return mapping, idx

    result, _ = parse_block(0, raw_lines[0][0])
    return result


def load_yaml(text: str) -> Any:
    """Parse YAML via PyYAML (aligned with fallback scalar rules) if installed, else built-in subset parser."""
    try:
        import yaml

        class _YAML12SafeLoader(yaml.SafeLoader):
            yaml_implicit_resolvers = {
                k: [
                    pair
                    for pair in v
                    if pair[0]
                    not in (
                        "tag:yaml.org,2002:bool",
                        "tag:yaml.org,2002:int",
                        "tag:yaml.org,2002:float",
                        "tag:yaml.org,2002:timestamp",
                    )
                ]
                for k, v in yaml.SafeLoader.yaml_implicit_resolvers.items()
            }
            yaml_constructors = dict(yaml.SafeLoader.yaml_constructors)

        _YAML12SafeLoader.add_implicit_resolver(
            "tag:yaml.org,2002:bool",
            re.compile(r"^(?:true|True|TRUE|false|False|FALSE)$"),
            list("tTfF"),
        )
        _YAML12SafeLoader.add_implicit_resolver(
            "tag:yaml.org,2002:int",
            re.compile(r"^[+-]?\d+$"),
            list("-+0123456789"),
        )
        _YAML12SafeLoader.add_implicit_resolver(
            "tag:yaml.org,2002:float",
            re.compile(r"^[+-]?\d+\.\d+(?:[eE][+-]?\d+)?$"),
            list("-+0123456789"),
        )
        _YAML12SafeLoader.add_constructor(
            "tag:yaml.org,2002:int",
            lambda loader, node: int(loader.construct_scalar(node), 10),
        )
        _YAML12SafeLoader.add_constructor(
            "tag:yaml.org,2002:float",
            lambda loader, node: float(loader.construct_scalar(node)),
        )
        loaded = yaml.load(text, Loader=_YAML12SafeLoader)
        return {} if loaded is None else loaded
    except ImportError:
        return _fallback_yaml_load(text)


def load_structured(path: Path) -> Any:
    """Load JSON or YAML file."""
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        return json.loads(text)
    return load_yaml(text)


def split_frontmatter(text: str) -> tuple[dict[str, Any], str]:
    """Extract leading YAML frontmatter dict and body text."""
    m = _FRONTMATTER_RE.match(text)
    if not m:
        return {}, text
    meta = load_yaml(m.group(1))
    if not isinstance(meta, dict):
        meta = {}
    return meta, text[m.end():]


# ---------- Tokenization & Chunking ----------


def tokenize_fts(text: str) -> list[str]:
    """Tokenize mixed English/Japanese text into normalized words + CJK bigrams for SQLite FTS5."""
    norm = unicodedata.normalize("NFKC", text).lower()
    tokens: list[str] = []
    tokens.extend(_WORD_RE.findall(norm))
    for run in _CJK_RUN_RE.findall(norm):
        if len(run) == 1:
            tokens.append(run)
        else:
            if len(run) <= 12:
                tokens.append(run)
            for i in range(len(run) - 1):
                tokens.append(run[i : i + 2])
    return tokens


def fts_index_string(text: str) -> str:
    """Space-joined token string stored in FTS5."""
    return " ".join(tokenize_fts(text))


def _fts_query_expr(question: str) -> tuple[str, list[str]]:
    raw_tokens = tokenize_fts(question)
    unique = list(dict.fromkeys(raw_tokens))
    if not unique:
        return "", []
    quoted = ['"' + t.replace('"', '""') + '"' for t in unique[:64]]
    return " OR ".join(quoted), unique


def chunk_markdown(body: str, title: str, key_facts: list[str] | None = None, max_chars: int = 500, overlap: int = 80) -> list[str]:
    """Split markdown/text into overlapping chunks respecting headings and paragraphs."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n+", body.strip()) if p.strip()]
    if not paragraphs:
        paragraphs = [title]
    raw_chunks: list[str] = []
    cur = ""
    for p in paragraphs:
        if len(p) > max_chars:
            if cur:
                raw_chunks.append(cur)
                cur = ""
            start = 0
            while start < len(p):
                piece = p[start : start + max_chars]
                raw_chunks.append(piece)
                if start + max_chars >= len(p):
                    break
                start += max(1, max_chars - overlap)
            continue
        cand = f"{cur}\n\n{p}" if cur else p
        if len(cand) <= max_chars:
            cur = cand
        else:
            raw_chunks.append(cur)
            tail = cur[-overlap:] if overlap > 0 and len(cur) > overlap else ""
            cur = f"{tail}\n\n{p}".strip() if tail and len(tail) + len(p) + 2 <= max_chars else p
    if cur:
        raw_chunks.append(cur)

    facts_prefix = ""
    if key_facts:
        facts_prefix = "Key Facts:\n" + "\n".join(f"- {f}" for f in key_facts) + "\n\n"
    out: list[str] = []
    for i, c in enumerate(raw_chunks):
        head = f"{title}\n" if title and title not in c[: len(title) + 8] else ""
        if i == 0 and facts_prefix:
            out.append(f"{head}{facts_prefix}{c}".strip())
        else:
            out.append(f"{head}{c}".strip())
    return out or [title]


# ---------- Metadata & Edge Normalization ----------


def _as_str_list(val: Any) -> list[str]:
    if val is None:
        return []
    if isinstance(val, str):
        s = val.strip()
        return [s] if s else []
    if isinstance(val, (list, tuple)):
        out = []
        for item in val:
            s = str(item).strip()
            if s:
                out.append(s)
        return out
    return [str(val).strip()]


def _first_heading(body: str) -> str | None:
    for ln in body.splitlines():
        m = _HEADING_RE.match(ln)
        if m:
            return m.group(2).strip()
    return None


def _normalize_meta(raw: dict[str, Any], rel_path: str, fallback_title: str) -> dict[str, Any]:
    stem = Path(rel_path).stem
    for suf in RULE_SUFFIXES:
        if rel_path.lower().endswith(suf):
            stem = Path(rel_path).name[: -len(suf)]
            break
    doc_id = str(raw.get("id") or stem).strip()
    title = str(raw.get("title") or fallback_title or doc_id).strip()
    key_facts = _as_str_list(raw.get("key_facts"))
    return {
        "id": doc_id,
        "stem": stem,
        "rel_path": rel_path,
        "title": title,
        "supersedes": _as_str_list(raw.get("supersedes")),
        "exception_of": _as_str_list(raw.get("exception_of")),
        "valid_from": str(raw["valid_from"]).strip() if raw.get("valid_from") is not None else None,
        "valid_until": str(raw["valid_until"]).strip() if raw.get("valid_until") is not None else None,
        "always_include": bool(raw.get("always_include", False)),
        "tags": _as_str_list(raw.get("tags")),
        "key_facts": key_facts,
        "clause": str(raw["clause"]).strip() if raw.get("clause") is not None else None,
    }


# ---------- Optional Dense Embedder & Cross-Encoder Reranker ----------


class Embedder:
    """Lazy-loaded dense text embedder via Hugging Face transformers + torch."""

    def __init__(self, model_name: str):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.model_name = model_name
        self.device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        if self.device in ("mps", "cuda"):
            self.model = self.model.half()
        self.model = self.model.to(self.device)
        self.model.eval()

    def encode(self, texts: Sequence[str], batch_size: int = 32) -> np.ndarray:
        import torch

        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        vecs: list[np.ndarray] = []
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                batch = list(texts[i : i + batch_size])
                inp = self.tokenizer(batch, padding=True, truncation=True, max_length=512, return_tensors="pt")
                inp = {k: v.to(self.device) for k, v in inp.items()}
                out = self.model(**inp)
                emb = out.last_hidden_state[:, 0].float()
                emb = torch.nn.functional.normalize(emb, p=2, dim=-1)
                vecs.append(emb.cpu().numpy().astype(np.float32))
        return np.vstack(vecs)


class Reranker:
    """Lazy-loaded cross-encoder reranker (e.g. BAAI/bge-reranker-v2-m3)."""

    def __init__(self, model_name: str):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.model_name = model_name
        self.device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        if self.device in ("mps", "cuda"):
            self.model = self.model.half()
        self.model = self.model.to(self.device)
        self.model.eval()

    def score(self, pairs: Sequence[tuple[str, str]], batch_size: int = 16) -> list[float]:
        import torch

        if not pairs:
            return []
        logits_all: list[float] = []
        with torch.no_grad():
            for i in range(0, len(pairs), batch_size):
                batch = pairs[i : i + batch_size]
                q_list = [p[0] for p in batch]
                d_list = [p[1] for p in batch]
                inp = self.tokenizer(q_list, d_list, padding=True, truncation=True, max_length=512, return_tensors="pt")
                inp = {k: v.to(self.device) for k, v in inp.items()}
                logits = self.model(**inp).logits.view(-1).float().cpu().tolist()
                logits_all.extend(float(x) for x in logits)
        return [1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, x)))) for x in logits_all]


# ---------- SQLite Schema & Incremental Indexing ----------


def _init_db(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS meta (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS documents (
            doc_id TEXT PRIMARY KEY,
            rel_path TEXT NOT NULL UNIQUE,
            sha256 TEXT NOT NULL,
            kind TEXT NOT NULL,
            title TEXT NOT NULL,
            body TEXT NOT NULL,
            meta_json TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS chunks (
            chunk_id INTEGER PRIMARY KEY AUTOINCREMENT,
            doc_id TEXT NOT NULL,
            chunk_idx INTEGER NOT NULL,
            title TEXT NOT NULL,
            text TEXT NOT NULL,
            fts_tokens TEXT NOT NULL,
            emb BLOB
        );
        CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id);
        CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
            fts_tokens,
            content='chunks',
            content_rowid='chunk_id'
        );
        CREATE TABLE IF NOT EXISTS edges (
            src_id TEXT NOT NULL,
            dst_id TEXT NOT NULL,
            edge_type TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_edges_type ON edges(edge_type, src_id, dst_id);
        CREATE TABLE IF NOT EXISTS table_rows (
            doc_id TEXT NOT NULL,
            row_idx INTEGER NOT NULL,
            row_json TEXT NOT NULL,
            search_text TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_table_rows_doc ON table_rows(doc_id);
        CREATE TABLE IF NOT EXISTS rules (
            doc_id TEXT PRIMARY KEY,
            rule_json TEXT NOT NULL
        );
        """
    )


def _is_ignored(path: Path, kb_root: Path) -> bool:
    rel = path.relative_to(kb_root)
    return any(part.startswith(".") or part.startswith("_") for part in rel.parts)


def _is_meta_sidecar(path: Path) -> bool:
    n = path.name.lower()
    return n.endswith(".meta.yaml") or n.endswith(".meta.yml") or n.endswith(".meta.json")


def _load_sidecar_meta(path: Path) -> dict[str, Any]:
    for suf in (".meta.yaml", ".meta.yml", ".meta.json"):
        cand = path.with_name(path.stem + suf)
        if cand.is_file():
            loaded = load_structured(cand)
            if isinstance(loaded, dict):
                return loaded
    return {}


def _classify_and_parse(path: Path, kb_root: Path) -> tuple[str, dict[str, Any], str, list[str], list[dict[str, Any]], dict[str, Any] | None] | None:
    """Return (kind, meta, body, chunks, table_rows, rule_dict) or None if skipped."""
    rel = path.relative_to(kb_root).as_posix()
    name_low = path.name.lower()
    ext = path.suffix.lower()

    if name_low.endswith(RULE_SUFFIXES):
        data = load_structured(path)
        if not isinstance(data, dict):
            return None
        return _parse_rule_entry(data, rel, path)

    if ext in SUPPORTED_DOC_EXTS:
        raw_text = path.read_text(encoding="utf-8")
        raw_meta, body = split_frontmatter(raw_text)
        fallback = _first_heading(body) or path.stem
        meta = _normalize_meta(raw_meta, rel, fallback)
        chunks = chunk_markdown(body, meta["title"], key_facts=meta["key_facts"])
        return "doc", meta, body.strip(), chunks, [], None

    if ext in SUPPORTED_TABLE_EXTS:
        delimiter = "\t" if ext == ".tsv" else ","
        with open(path, "r", encoding="utf-8", newline="") as f:
            rows = [dict(r) for r in csv.DictReader(f, delimiter=delimiter)]
        sidecar = _load_sidecar_meta(path)
        meta = _normalize_meta(sidecar, rel, path.stem)
        return _format_table_entry(rows, meta)

    if ext in SUPPORTED_STRUCT_EXTS:
        data = load_structured(path)
        if isinstance(data, dict) and (data.get("kind") == "rule" or ("inputs" in data and "outputs" in data)):
            return _parse_rule_entry(data, rel, path)
        if isinstance(data, list) and all(isinstance(x, dict) for x in data):
            sidecar = _load_sidecar_meta(path)
            meta = _normalize_meta(sidecar, rel, path.stem)
            return _format_table_entry(data, meta)
        if isinstance(data, dict) and isinstance(data.get("rows"), list):
            sidecar = {k: v for k, v in data.items() if k != "rows"}
            meta = _normalize_meta(sidecar, rel, path.stem)
            return _format_table_entry(data["rows"], meta)
    return None


def _format_table_entry(rows: list[dict[str, Any]], meta: dict[str, Any]) -> tuple[str, dict[str, Any], str, list[str], list[dict[str, Any]], None]:
    cols = list(rows[0].keys()) if rows else []
    body_lines = [f"# {meta['title']}", f"Columns: {', '.join(cols)}"]
    row_records: list[dict[str, Any]] = []
    chunks: list[str] = []
    overview = f"{meta['title']}\nColumns: {', '.join(cols)}"
    if meta["key_facts"]:
        overview += "\n" + "\n".join(f"- {kf}" for kf in meta["key_facts"])
    chunks.append(overview)
    for idx, row in enumerate(rows):
        kv_str = ", ".join(f"{k}: {v}" for k, v in row.items() if v is not None and str(v) != "")
        search_text = f"{meta['title']} | {kv_str}"
        row_records.append({"row_idx": idx, "row": row, "search_text": search_text})
        body_lines.append(f"- {kv_str}")
        chunks.append(search_text)
    return "table", meta, "\n".join(body_lines), chunks, row_records, None


def _parse_rule_entry(data: dict[str, Any], rel: str, path: Path) -> tuple[str, dict[str, Any], str, list[str], list[dict[str, Any]], dict[str, Any]]:
    meta = _normalize_meta(data, rel, path.stem)
    rule = dict(data)
    rule["id"] = meta["id"]
    rule["title"] = meta["title"]
    desc = str(rule.get("description") or "").strip()
    lines = [f"# {meta['title']}"]
    if meta["clause"]:
        lines.append(f"Clause: {meta['clause']}")
    if desc:
        lines.append(desc)
    if meta["tags"]:
        lines.append(f"Tags: {', '.join(meta['tags'])}")
    inputs = rule.get("inputs") or {}
    if isinstance(inputs, dict) and inputs:
        lines.append("Inputs:")
        for k, spec in inputs.items():
            if isinstance(spec, dict):
                parts = [f"- {k} ({spec.get('type', 'any')})"]
                if spec.get("description"):
                    parts.append(str(spec["description"]))
                if spec.get("choices"):
                    parts.append(f"choices={spec['choices']}")
                if spec.get("unit"):
                    parts.append(f"unit={spec['unit']}")
                lines.append(" ".join(parts))
    outputs = rule.get("outputs") or {}
    if isinstance(outputs, dict) and outputs:
        lines.append("Outputs: " + ", ".join(outputs.keys()))
    body = "\n".join(lines)
    chunks = chunk_markdown(body, meta["title"], key_facts=meta["key_facts"])
    return "rule", meta, body, chunks, [], rule


def _delete_doc(conn: sqlite3.Connection, doc_id: str) -> None:
    row_items = conn.execute("SELECT chunk_id, fts_tokens FROM chunks WHERE doc_id = ?", (doc_id,)).fetchall()
    for cid, fts_tok in row_items:
        conn.execute("INSERT INTO chunks_fts(chunks_fts, rowid, fts_tokens) VALUES ('delete', ?, ?)", (cid, fts_tok))
    conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
    conn.execute("DELETE FROM edges WHERE src_id = ?", (doc_id,))
    conn.execute("DELETE FROM table_rows WHERE doc_id = ?", (doc_id,))
    conn.execute("DELETE FROM rules WHERE doc_id = ?", (doc_id,))
    conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))


def _rebuild_edges(conn: sqlite3.Connection) -> None:
    """Rebuild and normalize all graph edges from stored documents.meta_json."""
    conn.execute("DELETE FROM edges")
    rows = conn.execute("SELECT doc_id, meta_json FROM documents").fetchall()
    known = {r[0] for r in rows}
    stem_map: dict[str, list[str]] = {}
    metas: list[tuple[str, dict[str, Any]]] = []
    for doc_id, mjson in rows:
        meta = json.loads(mjson)
        metas.append((doc_id, meta))
        stem = meta.get("stem")
        if stem:
            stem_map.setdefault(stem, []).append(doc_id)
    for doc_id, meta in metas:
        for edge_type in ("supersedes", "exception_of"):
            for target in meta.get(edge_type) or []:
                dst = target
                if dst not in known and dst in stem_map and len(stem_map[dst]) == 1:
                    dst = stem_map[dst][0]
                conn.execute(
                    "INSERT INTO edges(src_id, dst_id, edge_type) VALUES (?, ?, ?)",
                    (doc_id, dst, edge_type),
                )


def check_integrity(db_path: str | Path) -> None:
    """Verify SQLite and FTS5 index integrity; raises sqlite3.DatabaseError on corruption."""
    conn = sqlite3.connect(str(db_path))
    try:
        res = conn.execute("PRAGMA integrity_check").fetchone()
        if not res or res[0] != "ok":
            raise sqlite3.DatabaseError(f"SQLite integrity check failed: {res}")
        conn.execute("INSERT INTO chunks_fts(chunks_fts) VALUES ('integrity-check')")
    finally:
        conn.close()


def build_index(
    kb_dir: str | Path,
    db_path: str | Path,
    *,
    embed_model: str | None = None,
    use_dense: bool = True,
    embedder: Embedder | None = None,
) -> dict[str, Any]:
    """Build or incrementally update the SQLite KB index from KB_DIR."""
    kb_root = Path(kb_dir).resolve()
    if not kb_root.is_dir():
        raise FileNotFoundError(f"KB directory not found: {kb_root}")
    db_file = Path(db_path)
    db_file.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(str(db_file))
    try:
        _init_db(conn)
        prev_embed = conn.execute("SELECT value FROM meta WHERE key = 'embed_model'").fetchone()
        inferred_embed = embed_model or (getattr(embedder, "model_name", None) if embedder is not None else None)
        active_embed = inferred_embed if (use_dense and inferred_embed) else None
        force_reembed = bool(active_embed and (prev_embed is None or prev_embed[0] != active_embed))
        if not use_dense:
            active_embed = None

        conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('schema_version', ?)", (SCHEMA_VERSION,))
        if active_embed:
            conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('embed_model', ?)", (active_embed,))
        elif prev_embed and not use_dense:
            conn.execute("DELETE FROM meta WHERE key = 'embed_model'")

        existing = {
            rel: (doc_id, sha)
            for doc_id, rel, sha in conn.execute("SELECT doc_id, rel_path, sha256 FROM documents").fetchall()
        }

        current_files: dict[str, Path] = {}
        for path in sorted(kb_root.rglob("*")):
            if not path.is_file() or _is_ignored(path, kb_root) or _is_meta_sidecar(path):
                continue
            ext = path.suffix.lower()
            if ext in SUPPORTED_DOC_EXTS or ext in SUPPORTED_TABLE_EXTS or ext in SUPPORTED_STRUCT_EXTS:
                current_files[path.relative_to(kb_root).as_posix()] = path

        removed = 0
        for rel, (doc_id, _sha) in list(existing.items()):
            if rel not in current_files:
                _delete_doc(conn, doc_id)
                removed += 1

        added = 0
        updated = 0
        unchanged = 0
        pending_embed: list[tuple[int, str]] = []

        if active_embed and embedder is None:
            embedder = Embedder(active_embed)

        seen_ids: dict[str, str] = {}
        to_write: list[tuple[str, str, str, dict[str, Any], str, list[str], list[dict[str, Any]], dict[str, Any] | None]] = []

        for rel, path in current_files.items():
            raw_bytes = path.read_bytes()
            sidecar_bytes = b""
            for suf in (".meta.yaml", ".meta.yml", ".meta.json"):
                sc = path.with_name(path.stem + suf)
                if sc.is_file():
                    sidecar_bytes += sc.read_bytes()
            full_sha = hashlib.sha256(raw_bytes + sidecar_bytes).hexdigest()

            if rel in existing and existing[rel][1] == full_sha and not force_reembed:
                doc_id = existing[rel][0]
                if doc_id in seen_ids:
                    raise ValueError(f"duplicate doc_id {doc_id!r}: {seen_ids[doc_id]} and {rel}")
                seen_ids[doc_id] = rel
                unchanged += 1
                continue

            parsed = _classify_and_parse(path, kb_root)
            if parsed is None:
                if rel in existing:
                    _delete_doc(conn, existing[rel][0])
                    removed += 1
                continue
            kind, meta, body, chunk_texts, row_records, rule_dict = parsed
            doc_id = meta["id"]
            if doc_id in seen_ids:
                raise ValueError(f"duplicate doc_id {doc_id!r}: {seen_ids[doc_id]} and {rel}")
            seen_ids[doc_id] = rel
            to_write.append((rel, full_sha, kind, meta, body, chunk_texts, row_records, rule_dict))

        # Delete all old and incoming doc_ids before any insert so id moves/swaps stay atomic and parity-clean
        ids_to_delete: set[str] = set()
        for rel, _full_sha, _kind, meta, _body, _chunk_texts, _row_records, _rule_dict in to_write:
            doc_id = meta["id"]
            if rel in existing:
                ids_to_delete.add(existing[rel][0])
                updated += 1
            else:
                added += 1
            ids_to_delete.add(doc_id)
        for did in sorted(ids_to_delete):
            _delete_doc(conn, did)

        for rel, full_sha, kind, meta, body, chunk_texts, row_records, rule_dict in to_write:
            doc_id = meta["id"]

            conn.execute(
                "INSERT INTO documents(doc_id, rel_path, sha256, kind, title, body, meta_json) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (doc_id, rel, full_sha, kind, meta["title"], body, json.dumps(meta, ensure_ascii=False)),
            )
            for rr in row_records:
                conn.execute(
                    "INSERT INTO table_rows(doc_id, row_idx, row_json, search_text) VALUES (?, ?, ?, ?)",
                    (doc_id, rr["row_idx"], json.dumps(rr["row"], ensure_ascii=False), rr["search_text"]),
                )
            if rule_dict is not None:
                conn.execute(
                    "INSERT INTO rules(doc_id, rule_json) VALUES (?, ?)",
                    (doc_id, json.dumps(rule_dict, ensure_ascii=False)),
                )

            for cidx, ctext in enumerate(chunk_texts):
                fts_tok = fts_index_string(ctext)
                cur = conn.execute(
                    "INSERT INTO chunks(doc_id, chunk_idx, title, text, fts_tokens, emb) VALUES (?, ?, ?, ?, ?, NULL)",
                    (doc_id, cidx, meta["title"], ctext, fts_tok),
                )
                cid = int(cur.lastrowid)
                conn.execute("INSERT INTO chunks_fts(rowid, fts_tokens) VALUES (?, ?)", (cid, fts_tok))
                if embedder is not None:
                    pending_embed.append((cid, ctext))

        if pending_embed and embedder is not None:
            vecs = embedder.encode([t for _, t in pending_embed]).astype(np.float16)
            for (cid, _), vec in zip(pending_embed, vecs):
                conn.execute("UPDATE chunks SET emb = ? WHERE chunk_id = ?", (vec.tobytes(), cid))

        if added or updated or removed:
            _rebuild_edges(conn)
        conn.commit()
        total_docs = conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
        total_chunks = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    finally:
        conn.close()

    return {
        "kb_dir": str(kb_root),
        "db_path": str(db_file),
        "added": added,
        "updated": updated,
        "removed": removed,
        "unchanged": unchanged,
        "total_docs": total_docs,
        "total_chunks": total_chunks,
        "embed_model": active_embed,
    }


# ---------- Deterministic Rule Evaluator & Safe Expression Calculator ----------

from fractions import Fraction  # noqa: E402

MAX_NUM_STR_LEN = 64
MAX_NUM_EXP = 100
MAX_RESULT_DIGITS = 1000
_MAX_RESULT_BOUND = 10**MAX_RESULT_DIGITS
_THOUSANDS_RE = re.compile(r"^[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?$")
_EXP_RE = re.compile(r"[eE]([+-]?\d+)$")


def _check_fraction(val: Fraction) -> Fraction:
    if abs(val.numerator) >= _MAX_RESULT_BOUND or abs(val.denominator) >= _MAX_RESULT_BOUND:
        raise RuleError("numeric magnitude exceeds precision bound")
    return val


def _parse_fraction_str(raw: str, name: str = "value") -> Fraction:
    s = unicodedata.normalize("NFKC", str(raw)).strip()
    if not s or len(s) > MAX_NUM_STR_LEN:
        raise RuleError(f"{name}: numeric literal missing or exceeds max length ({MAX_NUM_STR_LEN})")
    if _THOUSANDS_RE.fullmatch(s):
        s = s.replace(",", "")
    m_exp = _EXP_RE.search(s)
    if m_exp:
        try:
            exp_val = int(m_exp.group(1))
        except ValueError as e:
            raise RuleError(f"{name}: invalid exponent in {raw!r}") from e
        if abs(exp_val) > MAX_NUM_EXP:
            raise RuleError(f"{name}: exponent {exp_val} exceeds limit ({MAX_NUM_EXP})")
    try:
        return _check_fraction(Fraction(s))
    except (ValueError, ZeroDivisionError) as e:
        raise RuleError(f"{name}: invalid number {raw!r}") from e


def _parse_expr(src: str) -> ast.Expression:
    try:
        tree = ast.parse(str(src), mode="eval")
    except SyntaxError as e:
        raise RuleError(f"syntax error in {src!r}: {e.msg}") from e
    for n in ast.walk(tree):
        ok = isinstance(
            n,
            (
                ast.Expression,
                ast.Constant,
                ast.Name,
                ast.Load,
                ast.BinOp,
                ast.UnaryOp,
                ast.BoolOp,
                ast.Compare,
                ast.IfExp,
                ast.Call,
                ast.List,
                ast.Tuple,
                ast.Add,
                ast.Sub,
                ast.Mult,
                ast.Div,
                ast.FloorDiv,
                ast.Mod,
                ast.USub,
                ast.UAdd,
                ast.Not,
                ast.And,
                ast.Or,
                ast.Eq,
                ast.NotEq,
                ast.Lt,
                ast.LtE,
                ast.Gt,
                ast.GtE,
                ast.In,
                ast.NotIn,
            ),
        )
        if not ok:
            raise RuleError(f"{type(n).__name__} is not allowed in {src!r}")
        if isinstance(n, ast.Call):
            if not isinstance(n.func, ast.Name) or n.func.id not in _ALLOWED_FUNCS or n.keywords:
                raise RuleError(f"unknown or disallowed function in {src!r}")
            expected = _ALLOWED_FUNCS[n.func.id]
            if expected is not None and len(n.args) != expected:
                raise RuleError(f"{n.func.id} takes {expected} argument(s) in {src!r}")
            if n.func.id == "sum" and not all(isinstance(a, ast.Name) for a in n.args):
                raise RuleError(f"sum takes (list_input, def_name) in {src!r}")
        if isinstance(n, ast.Constant) and not isinstance(n.value, (int, float, str, bool)):
            raise RuleError(f"constant {n.value!r} is not allowed in {src!r}")
    return tree


def _num(x: Any) -> Fraction:
    if isinstance(x, bool) or not isinstance(x, (int, Fraction)):
        raise RuleError(f"expected a number, got {x!r}")
    return Fraction(x)


def _eval_ast(node: ast.AST, get: Any, src: str) -> Any:
    if isinstance(node, ast.Expression):
        return _eval_ast(node.body, get, src)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, float):
            if not math.isfinite(node.value):
                raise RuleError(f"non-finite float in {src!r}")
            seg = ast.get_source_segment(src, node)
            return _parse_fraction_str(seg if seg is not None else str(node.value), "literal")
        if isinstance(node.value, int) and not isinstance(node.value, bool):
            return _check_fraction(Fraction(node.value))
        return node.value
    if isinstance(node, ast.Name):
        if node.id in ("true", "True"):
            return True
        if node.id in ("false", "False"):
            return False
        return get(node.id)
    if isinstance(node, ast.UnaryOp):
        v = _eval_ast(node.operand, get, src)
        if isinstance(node.op, ast.Not):
            return not bool(v)
        return _check_fraction(-_num(v) if isinstance(node.op, ast.USub) else _num(v))
    if isinstance(node, ast.BinOp):
        a, b = _num(_eval_ast(node.left, get, src)), _num(_eval_ast(node.right, get, src))
        if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and b == 0:
            raise RuleError(f"division by zero in {src!r}")
        if isinstance(node.op, ast.Add):
            return _check_fraction(a + b)
        if isinstance(node.op, ast.Sub):
            return _check_fraction(a - b)
        if isinstance(node.op, ast.Mult):
            return _check_fraction(a * b)
        if isinstance(node.op, ast.Div):
            return _check_fraction(a / b)
        if isinstance(node.op, ast.FloorDiv):
            return _check_fraction(Fraction(math.floor(a / b)))
        return _check_fraction(a % b)
    if isinstance(node, ast.BoolOp):
        if isinstance(node.op, ast.And):
            return all(bool(_eval_ast(v, get, src)) for v in node.values)
        return any(bool(_eval_ast(v, get, src)) for v in node.values)
    if isinstance(node, ast.Compare):
        left = _eval_ast(node.left, get, src)
        for op, right_node in zip(node.ops, node.comparators):
            right = _eval_ast(right_node, get, src)
            if isinstance(op, (ast.In, ast.NotIn)):
                if not isinstance(right, (list, tuple, str)):
                    raise RuleError(f"membership test requires list, tuple, or str in {src!r}")
                if isinstance(right, str) and not isinstance(left, str):
                    raise RuleError(f"string membership requires str left operand in {src!r}")
                ok = left in right
                ok = ok if isinstance(op, ast.In) else not ok
            elif isinstance(op, (ast.Eq, ast.NotEq)):
                ok = (left == right) if isinstance(op, ast.Eq) else (left != right)
            else:
                a, b = _num(left), _num(right)
                ok = {ast.Lt: a < b, ast.LtE: a <= b, ast.Gt: a > b, ast.GtE: a >= b}[type(op)]
            if not ok:
                return False
            left = right
        return True
    if isinstance(node, ast.IfExp):
        cond = _eval_ast(node.test, get, src)
        return _eval_ast(node.body, get, src) if cond else _eval_ast(node.orelse, get, src)
    if isinstance(node, (ast.List, ast.Tuple)):
        return [_eval_ast(e, get, src) for e in node.elts]
    if isinstance(node, ast.Call):
        fname = node.func.id
        if fname == "sum":
            return _check_fraction(get(node.args[0].id, each=node.args[1].id))
        fargs = [_eval_ast(a, get, src) for a in node.args]
        if fname == "reject":
            raise Rejected(str(fargs[0]))
        if fname in ("min", "max"):
            if not fargs:
                raise RuleError(f"{fname}() requires arguments in {src!r}")
            return _check_fraction({"min": min, "max": max}[fname](_num(x) for x in fargs))
        if fname in ("round_down", "round_up"):
            x, unit = _num(fargs[0]), _num(fargs[1])
            if unit <= 0:
                raise RuleError(f"{fname} unit must be positive in {src!r}")
            k = math.floor(x / unit) if fname == "round_down" else math.ceil(x / unit)
            return _check_fraction(Fraction(k) * unit)
        x = _num(fargs[0])
        if fname == "abs":
            return _check_fraction(abs(x))
        return _check_fraction(Fraction({"floor": math.floor, "ceil": math.ceil, "trunc": math.trunc}[fname](x)))
    raise RuleError(f"cannot evaluate {type(node).__name__} in {src!r}")


def _json_num(v: Any) -> Any:
    if isinstance(v, Fraction):
        if v.denominator == 1:
            return int(v.numerator)
        val = float(v)
        if Fraction(str(val)) == v:
            return val
        return f"{v.numerator}/{v.denominator}"
    return v


def eval_safe_expr(expr: str, env: dict[str, Any] | None = None) -> Any:
    """Evaluate a pure mathematical/logical expression with exact Fraction arithmetic."""
    src = str(expr)
    tree = _parse_expr(src)
    vars_env = dict(env or {})

    def _get(name: str, each: str | None = None) -> Any:
        if each is not None:
            raise RuleError("sum() is only valid inside a structured rule")
        if name not in vars_env:
            raise RuleError(f"unknown variable {name!r}")
        v = vars_env[name]
        if isinstance(v, float):
            return Fraction(str(v))
        return v

    return _json_num(_eval_ast(tree, _get, src))


def _norm_enum_str(val: Any) -> str:
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", str(val))).lower()


def _coerce_input(name: str, val: Any, spec: dict[str, Any]) -> Any:
    typ = str(spec.get("type", "number")).lower()
    if typ in ("int", "integer"):
        if isinstance(val, bool):
            raise RuleError(f"{name}: expected int, got bool")
        if isinstance(val, int):
            _check_fraction(Fraction(val))
            return int(val)
        if isinstance(val, float):
            if not math.isfinite(val):
                raise RuleError(f"{name}: non-finite float {val!r}")
            f = _parse_fraction_str(str(val), name)
            if f.denominator != 1:
                raise RuleError(f"{name}: expected integer, got {val!r}")
            return int(f.numerator)
        s = unicodedata.normalize("NFKC", str(val)).strip()
        if spec.get("unit"):
            s = re.sub(re.escape(str(spec["unit"])) + r"\s*$", "", s).strip()
        f = _parse_fraction_str(s, name)
        if f.denominator != 1:
            raise RuleError(f"{name}: expected integer, got {val!r}")
        return int(f.numerator)
    if typ in ("number", "float", "decimal"):
        if isinstance(val, bool):
            raise RuleError(f"{name}: expected number, got bool")
        if isinstance(val, (int, Fraction)):
            return _check_fraction(Fraction(val))
        if isinstance(val, float):
            if not math.isfinite(val):
                raise RuleError(f"{name}: non-finite float {val!r}")
            return _parse_fraction_str(str(val), name)
        s = unicodedata.normalize("NFKC", str(val)).strip()
        if spec.get("unit"):
            s = re.sub(re.escape(str(spec["unit"])) + r"\s*$", "", s).strip()
        return _parse_fraction_str(s, name)
    if typ in ("bool", "boolean"):
        if isinstance(val, bool):
            return val
        s = _norm_enum_str(val)
        if s in ("true", "1", "yes", "y", "はい", "あり", "対象"):
            return True
        if s in ("false", "0", "no", "n", "いいえ", "なし", "非対象"):
            return False
        raise RuleError(f"{name}: invalid bool {val!r}")
    if typ == "enum":
        s_norm = _norm_enum_str(val)
        choices = [str(c) for c in (spec.get("choices") or [])]
        aliases = spec.get("aliases") or {}
        for c in choices:
            if _norm_enum_str(c) == s_norm:
                return c
        for ak, av in aliases.items():
            if _norm_enum_str(ak) == s_norm:
                return str(av)
        if choices:
            raise RuleError(f"{name}: value {val!r} not in choices {choices}")
        return unicodedata.normalize("NFKC", str(val)).strip()
    if typ == "list":
        if not isinstance(val, list) or not all(isinstance(x, dict) for x in val):
            raise RuleError(f"{name}: expected list of objects")
        return [dict(x) for x in val]
    return val


class _RuleRunner:
    def __init__(self, rule: dict[str, Any], args: dict[str, Any]):
        self.rule = rule
        self.args = args
        self.memo: dict[str, Any] = {}
        self.stack: list[str] = []
        self.matched_clauses: list[str] = []
        self.evaluated_clauses: list[str] = []
        self.trace: list[dict[str, Any]] = []

    def add_matched_clause(self, cid: str | None) -> None:
        if cid and cid not in self.matched_clauses:
            self.matched_clauses.append(cid)

    def add_evaluated_clause(self, cid: str | None) -> None:
        if cid and cid not in self.evaluated_clauses:
            self.evaluated_clauses.append(cid)

    def get(self, name: str, each: str | None = None) -> Any:
        if each is not None:
            return self.eval_each(name, each)
        if name in self.memo:
            return self.memo[name]
        if name in self.stack:
            raise RuleError(f"cycle detected at {name!r}")
        self.stack.append(name)
        inputs = self.rule.get("inputs") or {}
        defs = self.rule.get("defs") or {}
        tables = self.rule.get("tables") or {}
        if name in inputs:
            if name not in self.args:
                raise RuleError(f"missing input {name!r}")
            val = self.args[name]
        elif name in defs:
            d = defs[name]
            if isinstance(d, dict):
                if "expr" not in d:
                    raise RuleError(f"def {name!r} missing 'expr'")
                expr = str(d["expr"])
                clause = d.get("clause") or d.get("rule")
            else:
                expr = str(d)
                clause = None
            val = _eval_ast(_parse_expr(expr), self.get, expr)
            self.add_evaluated_clause(clause)
            self.trace.append({"name": name, "clause": clause, "value": _json_num(val)})
        elif name in tables:
            val = self.eval_table(name)
        else:
            raise RuleError(f"unknown symbol {name!r}")
        self.stack.pop()
        self.memo[name] = val
        return val

    def eval_each(self, list_name: str, def_name: str) -> Fraction:
        key = f"sum({list_name},{def_name})"
        if key not in self.memo:
            total = Fraction(0)
            inputs_spec = self.rule.get("inputs") or {}
            list_meta = inputs_spec.get(list_name)
            item_spec = (list_meta.get("item") or list_meta.get("fields") or {}) if isinstance(list_meta, dict) else {}
            for idx, item in enumerate(self.get(list_name)):
                coerced_item: dict[str, Any] = {}
                if isinstance(item_spec, dict):
                    for fk, fspec in item_spec.items():
                        if (fk not in item or item.get(fk) is None) and isinstance(fspec, dict) and "default" in fspec:
                            coerced_item[fk] = _coerce_input(fk, fspec["default"], fspec)
                for ik, iv in item.items():
                    if iv is None and ik in coerced_item:
                        continue
                    ik_spec = item_spec.get(ik) or inputs_spec.get(ik)
                    if isinstance(ik_spec, dict):
                        coerced_item[ik] = _coerce_input(ik, iv, ik_spec)
                    elif isinstance(iv, float):
                        if not math.isfinite(iv):
                            raise RuleError(f"{ik}: non-finite float {iv!r}")
                        coerced_item[ik] = _parse_fraction_str(str(iv), ik)
                    elif isinstance(iv, int) and not isinstance(iv, bool):
                        coerced_item[ik] = _check_fraction(Fraction(iv))
                    else:
                        coerced_item[ik] = iv
                sub_args = {**self.args, **coerced_item}
                sub = _RuleRunner(self.rule, sub_args)
                # Ensure item keys are accessible even if not declared in top-level inputs
                for ik, iv in coerced_item.items():
                    if ik not in inputs_spec:
                        sub.memo[ik] = iv
                total = _check_fraction(total + _num(sub.get(def_name)))
                for c in sub.matched_clauses:
                    self.add_matched_clause(c)
                for c in sub.evaluated_clauses:
                    self.add_evaluated_clause(c)
                for tr in sub.trace:
                    self.trace.append({**tr, "item": f"{list_name}[{idx}]"})
            self.memo[key] = total
        return self.memo[key]

    def eval_table(self, name: str) -> Any:
        tbl = (self.rule.get("tables") or {})[name]
        if not isinstance(tbl, dict):
            raise RuleError(f"table {name!r} must be an object")
        if "cases" in tbl:
            for idx, case in enumerate(tbl["cases"] or []):
                if not isinstance(case, dict) or "value" not in case:
                    raise RuleError(f"table {name!r} case {idx} missing 'value'")
                when = str(case.get("when", "true"))
                if _eval_ast(_parse_expr(when), self.get, when):
                    val_expr = str(case["value"])
                    val = _eval_ast(_parse_expr(val_expr), self.get, val_expr)
                    clause = case.get("clause") or case.get("rule") or tbl.get("clause") or tbl.get("rule")
                    self.add_matched_clause(clause)
                    self.trace.append({"table": name, "case": idx, "clause": clause, "value": _json_num(val)})
                    return val
            raise RuleError(f"table {name!r}: no case matched")

        if "key" not in tbl:
            raise RuleError(f"table {name!r} missing 'key' or 'cases'")
        key_expr = str(tbl["key"])
        k = _num(_eval_ast(_parse_expr(key_expr), self.get, key_expr))
        for idx, row in enumerate(tbl.get("rows") or []):
            if not isinstance(row, dict) or "value" not in row:
                raise RuleError(f"table {name!r} row {idx} missing 'value'")
            lo, hi = row.get("lo"), row.get("hi")
            if lo is not None:
                lo_f = _parse_fraction_str(str(lo), f"{name}.rows[{idx}].lo")
                if k < lo_f or (k == lo_f and not row.get("lo_incl", True)):
                    continue
            if hi is not None:
                hi_f = _parse_fraction_str(str(hi), f"{name}.rows[{idx}].hi")
                if k > hi_f or (k == hi_f and not row.get("hi_incl", True)):
                    continue
            val_expr = str(row["value"])
            val = _eval_ast(_parse_expr(val_expr), lambda n, **kw: k if n == "x" else self.get(n, **kw), val_expr)
            clause = row.get("clause") or row.get("rule") or tbl.get("clause") or tbl.get("rule")
            self.add_matched_clause(clause)
            self.trace.append({"table": name, "key": _json_num(k), "row": idx, "clause": clause, "value": _json_num(val)})
            return val
        raise RuleError(f"table {name!r}: no row for key {_json_num(k)}")


def eval_rule(rule: dict[str, Any], raw_args: dict[str, Any]) -> dict[str, Any]:
    """Deterministically evaluate a structured rule with exact Fraction arithmetic."""
    rule_id = str(rule.get("id") or "rule")
    inputs_spec = rule.get("inputs") or {}
    if not isinstance(raw_args, dict):
        return {"status": "error", "rule_id": rule_id, "error": "args must be a JSON object"}

    normalized: dict[str, Any] = {}
    missing: list[str] = []
    missing_details: list[dict[str, Any]] = []
    errors: list[str] = []

    for name, spec in inputs_spec.items():
        spec = spec if isinstance(spec, dict) else {}
        val = raw_args.get(name)
        if val is None:
            if "default" in spec:
                val = spec["default"]
            elif spec.get("required", True):
                missing.append(name)
                missing_details.append({"name": name, "description": spec.get("description", ""), "choices": spec.get("choices")})
                continue
            else:
                normalized[name] = None
                continue
        try:
            normalized[name] = _coerce_input(name, val, spec)
        except (RuleError, TypeError, ValueError, OverflowError, ArithmeticError) as e:
            errors.append(str(e))

    if errors:
        return {"status": "error", "rule_id": rule_id, "error": "; ".join(errors)}
    if missing:
        return {
            "status": "missing_inputs",
            "rule_id": rule_id,
            "title": rule.get("title", rule_id),
            "missing": missing,
            "missing_details": missing_details,
            "provided": {k: _json_num(v) for k, v in normalized.items()},
        }

    runner = _RuleRunner(rule, normalized)
    if rule.get("clause"):
        runner.add_matched_clause(str(rule["clause"]))

    try:
        out_values: dict[str, Any] = {}
        for out_name, out_spec in (rule.get("outputs") or {}).items():
            if isinstance(out_spec, dict):
                if "expr" not in out_spec:
                    raise RuleError(f"output {out_name!r} missing 'expr'")
                expr = str(out_spec["expr"])
                clause = out_spec.get("clause") or out_spec.get("rule")
            else:
                expr = str(out_spec)
                clause = None
            val = _eval_ast(_parse_expr(expr), runner.get, expr)
            runner.add_evaluated_clause(clause)
            out_values[out_name] = _json_num(val)
        return {
            "status": "ok",
            "rule_id": rule_id,
            "title": rule.get("title", rule_id),
            "inputs": {k: _json_num(v) for k, v in normalized.items()},
            "outputs": out_values,
            "matched_clauses": runner.matched_clauses,
            "evaluated_clauses": runner.evaluated_clauses,
            "applied_clauses": runner.matched_clauses,
            "trace": runner.trace,
        }
    except Rejected as e:
        return {
            "status": "rejected",
            "rule_id": rule_id,
            "title": rule.get("title", rule_id),
            "reason": str(e),
            "matched_clauses": runner.matched_clauses,
            "evaluated_clauses": runner.evaluated_clauses,
            "applied_clauses": runner.matched_clauses,
        }
    except (RuleError, TypeError, ValueError, KeyError, OverflowError, ArithmeticError) as e:
        return {"status": "error", "rule_id": rule_id, "error": str(e)}


# ---------- Graph Resolution & Retrieval ----------


def _is_valid_as_of(meta: dict[str, Any], as_of: str) -> bool:
    vf = meta.get("valid_from")
    vu = meta.get("valid_until")
    if vf and as_of < str(vf):
        return False
    if vu and as_of > str(vu):
        return False
    return True


def resolve_graph(
    candidates: list[dict[str, Any]],
    docs_by_id: dict[str, dict[str, Any]],
    superseded_by: dict[str, list[str]],
    exceptions_for: dict[str, list[str]],
    *,
    as_of: str,
    top_k: int = 5,
    max_exceptions_per_doc: int = MAX_EXCEPTIONS_PER_DOC,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Resolve supersedes chains, validity dates, exception_of attachments, and core docs.

    Returns (resolved_hits, core_docs, resolution_log).
    """
    res_log: list[dict[str, Any]] = []

    def classify_successors(doc_id: str) -> tuple[str | None, bool]:
        """Walk all supersedes descendants (ignoring intermediate expiration) and return (chosen_valid_leaf, has_activated_descendant)."""
        visited: set[str] = {doc_id}
        queue = list(superseded_by.get(doc_id, []))
        descendants: list[str] = []
        while queue:
            nxt = queue.pop(0)
            if nxt in visited or nxt not in docs_by_id:
                continue
            visited.add(nxt)
            descendants.append(nxt)
            for child in superseded_by.get(nxt, []):
                if child not in visited and child in docs_by_id:
                    queue.append(child)

        if not descendants:
            return None, False

        activated = [
            d
            for d in descendants
            if not docs_by_id[d]["meta"].get("valid_from") or str(docs_by_id[d]["meta"]["valid_from"]) <= as_of
        ]
        valid_desc = [d for d in descendants if _is_valid_as_of(docs_by_id[d]["meta"], as_of)]
        if not valid_desc:
            return None, bool(activated)

        valid_set = set(valid_desc)

        def has_valid_downstream(node_id: str) -> bool:
            seen = {node_id}
            q = list(superseded_by.get(node_id, []))
            while q:
                c = q.pop(0)
                if c in seen or c not in docs_by_id:
                    continue
                seen.add(c)
                if c in valid_set:
                    return True
                q.extend(superseded_by.get(c, []))
            return False

        terminals = [d for d in valid_desc if not has_valid_downstream(d)]
        if len(terminals) > 1:
            terminals_sorted = sorted(
                terminals,
                key=lambda d: (str(docs_by_id[d]["meta"].get("valid_from") or ""), d),
                reverse=True,
            )
            chosen = terminals_sorted[0]
            res_log.append(
                {
                    "action": "supersedes_branch_ambiguity",
                    "from": doc_id,
                    "candidates": terminals_sorted,
                    "chosen": chosen,
                }
            )
            return chosen, True
        return terminals[0], True

    merged: dict[str, dict[str, Any]] = {}
    for cand in candidates:
        did = cand["doc_id"]
        if did not in docs_by_id:
            continue
        succ, has_activated = classify_successors(did)
        if succ and succ != did:
            res_log.append({"action": "supersedes_replace", "from": did, "to": succ})
            did = succ
            cand_entry = {
                **cand,
                "doc_id": succ,
                "kind": docs_by_id[succ]["kind"],
                "title": docs_by_id[succ]["title"],
                "meta": docs_by_id[succ]["meta"],
                "replaced_from": cand["doc_id"],
            }
            cand_entry.pop("chunk_text", None)
        elif has_activated:
            res_log.append({"action": "superseded_all_expired", "doc_id": did, "as_of": as_of})
            continue
        else:
            if not _is_valid_as_of(docs_by_id[did]["meta"], as_of):
                res_log.append({"action": "expired_drop", "doc_id": did, "as_of": as_of})
                continue
            cand_entry = dict(cand)

        if did not in merged or cand_entry["score"] > merged[did]["score"]:
            merged[did] = cand_entry

    ordered = sorted(merged.values(), key=lambda x: (-x["score"], x["doc_id"]))[:top_k]

    # Attach valid exception_of docs linked to any surviving hit
    existing_ids = {x["doc_id"] for x in ordered}
    attached_exceptions: list[dict[str, Any]] = []
    for hit in ordered:
        count = 0
        for exc_id in exceptions_for.get(hit["doc_id"], []):
            if count >= max_exceptions_per_doc:
                break
            succ_exc, has_act_exc = classify_successors(exc_id)
            if succ_exc:
                target_exc = succ_exc
            elif has_act_exc:
                continue
            else:
                target_exc = exc_id
            if target_exc in existing_ids or target_exc not in docs_by_id:
                continue
            exc_doc = docs_by_id[target_exc]
            if not _is_valid_as_of(exc_doc["meta"], as_of):
                continue
            existing_ids.add(target_exc)
            count += 1
            res_log.append({"action": "exception_attach", "base": hit["doc_id"], "exception": target_exc})
            attached_exceptions.append(
                {
                    "doc_id": target_exc,
                    "kind": exc_doc["kind"],
                    "title": exc_doc["title"],
                    "score": round(hit["score"] * 0.98, 6),
                    "meta": exc_doc["meta"],
                    "reason": f"exception_of:{hit['doc_id']}",
                }
            )

    final_hits = ordered + attached_exceptions

    core_docs: list[dict[str, Any]] = []
    final_ids = {x["doc_id"] for x in final_hits}
    for did, d in sorted(docs_by_id.items()):
        if d["meta"].get("always_include") and _is_valid_as_of(d["meta"], as_of):
            succ_core, has_act_core = classify_successors(did)
            if succ_core or has_act_core:
                continue
            if did not in final_ids:
                core_docs.append({"doc_id": did, "kind": d["kind"], "title": d["title"], "meta": d["meta"]})

    return final_hits, core_docs, res_log


def _fetch_doc_content(
    conn: sqlite3.Connection,
    doc_id: str,
    docs_by_id: dict[str, dict[str, Any]],
    q_tokens: list[str],
    best_chunk_text: str | None = None,
) -> dict[str, Any]:
    doc = docs_by_id[doc_id]
    kind = doc["kind"]
    if kind == "rule":
        row = conn.execute("SELECT rule_json FROM rules WHERE doc_id = ?", (doc_id,)).fetchone()
        rule = json.loads(row[0]) if row else None
        return {"text": doc["body"], "rule": rule, "rows": []}
    if kind == "table":
        trows = conn.execute(
            "SELECT row_idx, row_json, search_text FROM table_rows WHERE doc_id = ? ORDER BY row_idx",
            (doc_id,),
        ).fetchall()
        qset = set(q_tokens)
        scored_rows: list[tuple[int, int, dict[str, Any]]] = []
        for ridx, rjson, stext in trows:
            rtoks = set(tokenize_fts(stext))
            overlap = len(qset & rtoks)
            scored_rows.append((overlap, -ridx, json.loads(rjson)))
        if len(scored_rows) <= 15:
            picked = [r[2] for r in sorted(scored_rows, key=lambda x: -x[1])]
        else:
            scored_rows.sort(key=lambda x: (-x[0], -x[1]))
            picked = [r[2] for r in scored_rows[:10]]
        return {"text": doc["body"], "rule": None, "rows": picked}

    # Natural text doc
    if len(doc["body"]) > 1500:
        chunks = [
            r[0]
            for r in conn.execute("SELECT text FROM chunks WHERE doc_id = ? ORDER BY chunk_idx", (doc_id,)).fetchall()
        ]
        if len(chunks) <= 3:
            text = doc["body"]
        else:
            chosen = best_chunk_text
            if chosen is None and chunks:
                qset = set(q_tokens)
                chosen = max(chunks, key=lambda c: len(qset & set(tokenize_fts(c)))) if qset else chunks[0]
            kf = doc["meta"].get("key_facts") or []
            kf_block = ("Key Facts:\n" + "\n".join(f"- {f}" for f in kf) + "\n\n") if kf else ""
            text = kf_block + (chosen or doc["body"])
    else:
        text = doc["body"]
    return {"text": text, "rule": None, "rows": []}


def _extract_gate_features(
    q_vec: np.ndarray | None,
    dense_sims: np.ndarray | None,
    bm25_ranked: list[tuple[str, tuple[float, int, str]]],
    rrf_scores: dict[str, float],
    pool_ids: list[str],
    *,
    use_emb: bool,
) -> np.ndarray:
    """Build fixed-order linear gate feature vector from query embedding and scalar retrieval signals."""
    if dense_sims is not None and dense_sims.size > 0:
        s = np.sort(np.asarray(dense_sims, dtype=np.float32))[::-1]
        top1_dense = float(s[0])
        top5_dense = float(s[:5].mean())
        gap_top5 = top1_dense - top5_dense
        gap_med = top1_dense - float(np.median(s))
    else:
        top1_dense = 0.0
        top5_dense = 0.0
        gap_top5 = 0.0
        gap_med = 0.0
    top1_bm25 = (float(bm25_ranked[0][1][0]) / 20.0) if bm25_ranked else 0.0
    top1_rrf = (float(rrf_scores[pool_ids[0]]) * 30.0) if pool_ids else 0.0
    scalar = np.array([top1_dense, top5_dense, gap_top5, gap_med, top1_bm25, top1_rrf], dtype=np.float32)
    if use_emb:
        if q_vec is None:
            raise ValueError("gate requires dense query embeddings")
        return np.concatenate([np.asarray(q_vec, dtype=np.float32).reshape(-1), scalar])
    return scalar


class GateModel:
    """Linear abstention gate serialized safely as a pickle-free .npz artifact."""

    def __init__(
        self,
        w: np.ndarray,
        b: float,
        mu: np.ndarray,
        sd: np.ndarray,
        *,
        threshold: float = DEFAULT_GATE_THRESHOLD,
        embed_model: str | None = None,
        use_emb: bool = True,
        meta: dict[str, Any] | None = None,
    ):
        self.w = np.asarray(w, dtype=np.float32).reshape(-1)
        self.b = float(b)
        self.mu = np.asarray(mu, dtype=np.float32).reshape(-1)
        self.sd = np.asarray(sd, dtype=np.float32).reshape(-1)
        dim = self.w.shape[0]
        if dim == 0 or self.mu.shape != (dim,) or self.sd.shape != (dim,):
            raise ValueError("invalid gate parameter shapes")
        if not (np.all(np.isfinite(self.w)) and np.isfinite(self.b) and np.all(np.isfinite(self.mu)) and np.all(np.isfinite(self.sd))):
            raise ValueError("gate parameters contain non-finite values")
        if np.any(self.sd <= 0):
            raise ValueError("gate scale parameters must be positive")
        self.threshold = float(threshold)
        self.embed_model = embed_model
        self.use_emb = bool(use_emb)
        self.meta = dict(meta or {})

    def predict_proba(self, feats: np.ndarray) -> np.ndarray:
        """Compute in-domain probabilities for shape (N, D) or (D,) feature arrays."""
        arr = np.asarray(feats, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.ndim != 2 or arr.shape[1] != self.w.shape[0]:
            raise ValueError(f"gate feature dim mismatch: got {arr.shape[-1] if arr.ndim >= 1 else None}, expected {self.w.shape[0]}")
        z = (arr - self.mu) / self.sd
        logits = np.clip(z @ self.w + self.b, -40.0, 40.0)
        return (1.0 / (1.0 + np.exp(-logits))).astype(np.float32)

    def predict_one(self, feat: np.ndarray) -> float:
        """Compute scalar in-domain probability for a single feature vector."""
        arr = np.asarray(feat, dtype=np.float32)
        if arr.ndim != 1 or arr.shape[0] != self.w.shape[0]:
            raise ValueError(f"gate feature dim mismatch: got {arr.shape}, expected ({self.w.shape[0]},)")
        return float(self.predict_proba(arr)[0])

    def save(self, path: str | Path) -> Path:
        """Save gate parameters and UTF-8 JSON metadata to a pickle-free .npz file."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        meta_obj = {
            **self.meta,
            "format": GATE_FORMAT_VERSION,
            "threshold": self.threshold,
            "embed_model": self.embed_model,
            "use_emb": self.use_emb,
            "feat_dim": int(self.w.shape[0]),
        }
        meta_bytes = np.frombuffer(json.dumps(meta_obj, ensure_ascii=False).encode("utf-8"), dtype=np.uint8)
        with out.open("wb") as f:
            np.savez(
                f,
                w=self.w,
                b=np.array([self.b], dtype=np.float32),
                mu=self.mu,
                sd=self.sd,
                meta_json=meta_bytes,
            )
        return out

    @classmethod
    def load(cls, path: str | Path) -> GateModel:
        """Load and validate a GateModel from a .npz file without pickle deserialization."""
        p = Path(path)
        if not p.exists():
            raise ValueError(f"gate artifact not found: {p}")
        try:
            with np.load(str(p), allow_pickle=False) as data:
                for req in ("w", "b", "mu", "sd", "meta_json"):
                    if req not in data:
                        raise ValueError(f"missing {req!r} in gate artifact: {p}")
                raw_meta = np.asarray(data["meta_json"], dtype=np.uint8).tobytes().decode("utf-8")
                meta = json.loads(raw_meta)
                if not isinstance(meta, dict) or meta.get("format") != GATE_FORMAT_VERSION:
                    raise ValueError(f"unsupported gate artifact format in {p}")
                b_arr = np.asarray(data["b"], dtype=np.float32).reshape(-1)
                if b_arr.shape != (1,):
                    raise ValueError(f"invalid bias shape in gate artifact: {p}")
                return cls(
                    np.asarray(data["w"], dtype=np.float32),
                    float(b_arr[0]),
                    np.asarray(data["mu"], dtype=np.float32),
                    np.asarray(data["sd"], dtype=np.float32),
                    threshold=float(meta.get("threshold", DEFAULT_GATE_THRESHOLD)),
                    embed_model=meta.get("embed_model"),
                    use_emb=bool(meta.get("use_emb", True)),
                    meta=meta,
                )
        except ValueError:
            raise
        except Exception as e:
            raise ValueError(f"invalid gate artifact {p}: {e}") from e


def _auroc_binary(labels: np.ndarray, scores: np.ndarray) -> float:
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if pos.size == 0 or neg.size == 0:
        return 0.0
    diff = pos[:, None] - neg[None, :]
    wins = float((diff > 0).sum() + 0.5 * (diff == 0).sum())
    return round(wins / float(pos.size * neg.size), 4)


def _retrieve_rrf_candidates(
    conn: sqlite3.Connection,
    question: str,
    *,
    q_vec: np.ndarray | None = None,
    chunk_rows: list[tuple[int, str, str, bytes]] | None = None,
    chunk_mat: np.ndarray | None = None,
) -> tuple[
    list[str],
    list[tuple[str, tuple[float, int, str]]],
    dict[str, tuple[float, int, str]],
    np.ndarray | None,
    dict[str, float],
    dict[str, tuple[int, str]],
    list[str],
]:
    fts_expr, q_tokens = _fts_query_expr(question)
    bm25_best_doc: dict[str, tuple[float, int, str]] = {}
    if fts_expr:
        sql = """
            SELECT c.chunk_id, c.doc_id, c.text, -bm25(chunks_fts) AS score
            FROM chunks_fts
            JOIN chunks c ON chunks_fts.rowid = c.chunk_id
            WHERE chunks_fts MATCH ?
            ORDER BY bm25(chunks_fts)
            LIMIT ?
        """
        for cid, did, ctext, sc in conn.execute(sql, (fts_expr, RETRIEVE_DEPTH * 3)).fetchall():
            sc_f = max(0.0, float(sc))
            if did not in bm25_best_doc or sc_f > bm25_best_doc[did][0]:
                bm25_best_doc[did] = (sc_f, int(cid), ctext)
    bm25_ranked = sorted(bm25_best_doc.items(), key=lambda x: (-x[1][0], x[0]))[:RETRIEVE_DEPTH]

    dense_best_doc: dict[str, tuple[float, int, str]] = {}
    sims: np.ndarray | None = None
    if q_vec is not None and chunk_rows and chunk_mat is not None and chunk_mat.size > 0:
        sims = chunk_mat @ q_vec
        for idx, sim in enumerate(sims.tolist()):
            cid, did, ctext, _ = chunk_rows[idx]
            if did not in dense_best_doc or sim > dense_best_doc[did][0]:
                dense_best_doc[did] = (float(sim), int(cid), ctext)
    dense_ranked = sorted(dense_best_doc.items(), key=lambda x: (-x[1][0], x[0]))[:RETRIEVE_DEPTH]

    rrf_scores: dict[str, float] = {}
    best_chunk_for_doc: dict[str, tuple[int, str]] = {}
    best_rrf_rank: dict[str, int] = {}
    for ranked in (bm25_ranked, dense_ranked):
        for rank, (did, (_sc, cid, ctext)) in enumerate(ranked):
            rrf_scores[did] = rrf_scores.get(did, 0.0) + 1.0 / (RRF_K + rank + 1)
            if did not in best_rrf_rank or rank < best_rrf_rank[did]:
                best_rrf_rank[did] = rank
                best_chunk_for_doc[did] = (cid, ctext)
    pool_ids = sorted(rrf_scores, key=lambda d: (-rrf_scores[d], d))[:RERANK_POOL]
    return q_tokens, bm25_ranked, dense_best_doc, sims, rrf_scores, best_chunk_for_doc, pool_ids


def train_gate(
    db_path: str | Path,
    examples: list[dict[str, Any]],
    out_path: str | Path | None = None,
    *,
    embed_model: str | None = None,
    use_dense: bool = True,
    embedder: Embedder | None = None,
    threshold: float = DEFAULT_GATE_THRESHOLD,
    l2: float = 2.0,
    lr: float = 0.05,
    steps: int = 180,
) -> tuple[GateModel, dict[str, Any]]:
    """Train a fast NumPy AdamW logistic abstention gate over KB query embeddings and retrieval features."""
    if not examples:
        raise ValueError("examples must be non-empty")
    questions: list[str] = []
    labels: list[float] = []
    for idx, ex in enumerate(examples):
        if not isinstance(ex, dict):
            raise ValueError(f"example {idx} must be an object")
        q = ex.get("question")
        if not isinstance(q, str) or not q.strip():
            raise ValueError(f"example {idx} requires non-empty string 'question'")
        if "label" in ex:
            raw_y = ex["label"]
            y_val = 1.0 if (raw_y is True or raw_y == 1) else (0.0 if (raw_y is False or raw_y == 0) else None)
        elif "in_domain" in ex and isinstance(ex["in_domain"], bool):
            y_val = 1.0 if ex["in_domain"] else 0.0
        else:
            y_val = None
        if y_val is None:
            raise ValueError(f"example {idx} requires binary 'label' (0/1/bool) or boolean 'in_domain'")
        questions.append(q)
        labels.append(y_val)

    y_arr = np.asarray(labels, dtype=np.float64)
    n_pos = int((y_arr == 1.0).sum())
    n_neg = int((y_arr == 0.0).sum())
    if n_pos == 0 or n_neg == 0:
        raise ValueError("train_gate requires at least 1 positive and 1 negative example")

    t_total0 = time.perf_counter()
    conn = sqlite3.connect(str(db_path))
    try:
        meta_embed = conn.execute("SELECT value FROM meta WHERE key = 'embed_model'").fetchone()
        active_embed = (
            (embed_model or (getattr(embedder, "model_name", None) if embedder is not None else None) or (meta_embed[0] if meta_embed else None))
            if use_dense
            else None
        )
        chunk_rows = (
            conn.execute("SELECT chunk_id, doc_id, text, emb FROM chunks WHERE emb IS NOT NULL").fetchall()
            if active_embed
            else []
        )
        use_emb = bool(active_embed and chunk_rows)
        chunk_mat = (
            np.vstack([np.frombuffer(r[3], dtype=np.float16).astype(np.float32) for r in chunk_rows])
            if use_emb
            else None
        )
        q_vecs: np.ndarray | None = None
        if use_emb:
            if embedder is None:
                embedder = Embedder(active_embed)
            q_vecs = embedder.encode(questions)

        feats = []
        for i, q in enumerate(questions):
            qv = q_vecs[i] if q_vecs is not None else None
            _qt, bm25_ranked, _dbest, sims, rrf_scores, _bchunk, pool_ids = _retrieve_rrf_candidates(
                conn,
                q,
                q_vec=qv,
                chunk_rows=chunk_rows,
                chunk_mat=chunk_mat,
            )
            feats.append(_extract_gate_features(qv, sims, bm25_ranked, rrf_scores, pool_ids, use_emb=use_emb))
    finally:
        conn.close()

    t_fit0 = time.perf_counter()
    X = np.vstack(feats).astype(np.float64)
    mu = X.mean(axis=0)
    sd = np.maximum(X.std(axis=0), 1e-4)
    Xn = (X - mu) / sd

    dim = Xn.shape[1]
    w = np.zeros(dim, dtype=np.float64)
    b = 0.0
    m_w = np.zeros(dim, dtype=np.float64)
    v_w = np.zeros(dim, dtype=np.float64)
    m_b = 0.0
    v_b = 0.0
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    sample_w = np.where(y_arr == 1.0, 0.5 / float(n_pos), 0.5 / float(n_neg))
    for step in range(1, max(1, int(steps)) + 1):
        logits = np.clip(Xn @ w + b, -40.0, 40.0)
        p = 1.0 / (1.0 + np.exp(-logits))
        diff = (p - y_arr) * sample_w
        g_w = Xn.T @ diff
        g_b = float(diff.sum())
        w *= 1.0 - float(lr) * float(l2)
        b *= 1.0 - float(lr) * float(l2)
        m_w = beta1 * m_w + (1.0 - beta1) * g_w
        v_w = beta2 * v_w + (1.0 - beta2) * (g_w * g_w)
        m_b = beta1 * m_b + (1.0 - beta1) * g_b
        v_b = beta2 * v_b + (1.0 - beta2) * (g_b * g_b)
        m_w_hat = m_w / (1.0 - beta1**step)
        v_w_hat = v_w / (1.0 - beta2**step)
        m_b_hat = m_b / (1.0 - beta1**step)
        v_b_hat = v_b / (1.0 - beta2**step)
        w -= float(lr) * m_w_hat / (np.sqrt(v_w_hat) + eps)
        b -= float(lr) * m_b_hat / (math.sqrt(v_b_hat) + eps)
    fit_sec = round(time.perf_counter() - t_fit0, 4)

    gate_model = GateModel(
        w.astype(np.float32),
        float(b),
        mu.astype(np.float32),
        sd.astype(np.float32),
        threshold=float(threshold),
        embed_model=active_embed if use_emb else None,
        use_emb=use_emb,
        meta={"n_examples": len(examples), "n_pos": n_pos, "n_neg": n_neg},
    )
    train_probs = gate_model.predict_proba(X.astype(np.float32))
    train_acc = round(float(((train_probs >= float(threshold)).astype(np.float64) == y_arr).mean()), 4)
    train_auroc = _auroc_binary(y_arr.astype(np.int64), train_probs)
    if out_path is not None:
        gate_model.save(out_path)
    total_sec = round(time.perf_counter() - t_total0, 4)
    report = {
        "n_examples": len(examples),
        "n_pos": n_pos,
        "n_neg": n_neg,
        "feat_dim": dim,
        "use_emb": use_emb,
        "embed_model": gate_model.embed_model,
        "threshold": float(threshold),
        "train_accuracy": train_acc,
        "train_auroc": train_auroc,
        "fit_sec": fit_sec,
        "train_sec": total_sec,
        "out_path": str(out_path) if out_path is not None else None,
    }
    return gate_model, report


def query_kb(
    db_path: str | Path,
    question: str,
    *,
    top_k: int = 5,
    as_of: str | None = None,
    embed_model: str | None = None,
    rerank_model: str | None = None,
    use_dense: bool = True,
    gate: GateModel | str | Path | None = None,
    gate_threshold: float | None = None,
    low_threshold: float = DEFAULT_LOW_THRESHOLD,
    high_threshold: float = DEFAULT_HIGH_THRESHOLD,
    embedder: Embedder | None = None,
    reranker: Reranker | None = None,
    include_core_on_bypass: bool = False,
) -> dict[str, Any]:
    """Query KB with hybrid search (FTS5+dense RRF), optional gate/reranker, graph resolution, and 3-band gating."""
    if as_of is not None:
        if not isinstance(as_of, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", as_of.strip()):
            raise ValueError("as_of must be an ISO YYYY-MM-DD date string")
        as_of_date = dt.date.fromisoformat(as_of.strip()).isoformat()
    else:
        as_of_date = dt.date.today().isoformat()
    gate_obj: GateModel | None = (
        gate if isinstance(gate, GateModel) else (GateModel.load(gate) if gate is not None else None)
    )
    conn = sqlite3.connect(str(db_path))
    try:
        doc_rows = conn.execute("SELECT doc_id, rel_path, kind, title, body, meta_json FROM documents").fetchall()
        docs_by_id = {
            did: {"doc_id": did, "rel_path": rel, "kind": kind, "title": title, "body": body, "meta": json.loads(mjson)}
            for did, rel, kind, title, body, mjson in doc_rows
        }
        if not docs_by_id:
            return {
                "question": question,
                "as_of": as_of_date,
                "band": "bypass",
                "top_score": 0.0,
                "hits": [],
                "core_docs": [],
                "resolution_log": [],
            }

        superseded_by: dict[str, list[str]] = {}
        exceptions_for: dict[str, list[str]] = {}
        for src, dst, etype in conn.execute("SELECT src_id, dst_id, edge_type FROM edges").fetchall():
            if etype == "supersedes":
                superseded_by.setdefault(dst, []).append(src)
            elif etype == "exception_of":
                exceptions_for.setdefault(dst, []).append(src)

        meta_embed = conn.execute("SELECT value FROM meta WHERE key = 'embed_model'").fetchone()
        active_embed = (
            (embed_model or (getattr(embedder, "model_name", None) if embedder is not None else None) or (meta_embed[0] if meta_embed else None))
            if use_dense
            else None
        )
        if gate_obj is not None and gate_obj.use_emb:
            if not active_embed or (gate_obj.embed_model and gate_obj.embed_model != active_embed):
                raise ValueError(f"gate embed_model mismatch: gate={gate_obj.embed_model!r} index={active_embed!r}")

        q_vec: np.ndarray | None = None
        chunk_rows: list[tuple[int, str, str, bytes]] = []
        chunk_mat: np.ndarray | None = None
        if active_embed:
            chunk_rows = conn.execute("SELECT chunk_id, doc_id, text, emb FROM chunks WHERE emb IS NOT NULL").fetchall()
            if chunk_rows:
                if embedder is None:
                    embedder = Embedder(active_embed)
                q_vec = embedder.encode([question])[0]
                chunk_mat = np.vstack([np.frombuffer(r[3], dtype=np.float16).astype(np.float32) for r in chunk_rows])

        # 1-3. FTS5 BM25 + Dense similarity + RRF Fusion
        q_tokens, bm25_ranked, dense_best_doc, sims, rrf_scores, best_chunk_for_doc, pool_ids = _retrieve_rrf_candidates(
            conn,
            question,
            q_vec=q_vec,
            chunk_rows=chunk_rows,
            chunk_mat=chunk_mat,
        )

        # 3.5 Optional fast learned 2-stage abstention gate (before cross-encoder reranker)
        gate_score: float | None = None
        gate_passed = False
        if gate_obj is not None:
            feat = _extract_gate_features(
                q_vec,
                sims,
                bm25_ranked,
                rrf_scores,
                pool_ids,
                use_emb=gate_obj.use_emb,
            )
            gate_score = gate_obj.predict_one(feat)
            eff_thr = gate_obj.threshold if gate_threshold is None else float(gate_threshold)
            if gate_score < eff_thr:
                core_docs: list[dict[str, Any]] = []
                if include_core_on_bypass:
                    _, core_docs, _ = resolve_graph(
                        [], docs_by_id, superseded_by, exceptions_for, as_of=as_of_date, top_k=top_k
                    )
                    for item in core_docs:
                        item.update(_fetch_doc_content(conn, item["doc_id"], docs_by_id, q_tokens))
                gscore_r = round(gate_score, 6)
                return {
                    "question": question,
                    "as_of": as_of_date,
                    "band": "bypass",
                    "top_score": gscore_r,
                    "gate_score": gscore_r,
                    "hits": [],
                    "core_docs": core_docs,
                    "resolution_log": [{"event": "gate_bypass", "gate_score": gscore_r, "threshold": eff_thr}],
                }
            gate_passed = True

        # 4. Scoring (Cross-encoder reranker if available, else calibrated BM25/Dense score)
        raw_candidates: list[dict[str, Any]] = []
        if pool_ids and (reranker is not None or rerank_model):
            if reranker is None and rerank_model:
                reranker = Reranker(rerank_model)
            assert reranker is not None
            pairs = [(question, best_chunk_for_doc[did][1]) for did in pool_ids]
            ce_scores = reranker.score(pairs)
            for did, sc in zip(pool_ids, ce_scores):
                d = docs_by_id[did]
                raw_candidates.append(
                    {
                        "doc_id": did,
                        "kind": d["kind"],
                        "title": d["title"],
                        "score": round(float(sc), 6),
                        "meta": d["meta"],
                        "chunk_text": best_chunk_for_doc[did][1],
                        "reason": "rerank",
                    }
                )
        else:
            qset = set(q_tokens)
            for did in pool_ids:
                d = docs_by_id[did]
                ctext = best_chunk_for_doc[did][1]
                bm_sc = bm25_best_doc_sc(bm25_ranked, did)
                dn_sc = dense_best_doc[did][0] if did in dense_best_doc else 0.0
                overlap = (len(qset & set(tokenize_fts(ctext))) / max(1, len(qset))) if qset else 0.0
                if bm_sc > 0:
                    bm_norm = max((bm_sc / (bm_sc + 2.0)) * (0.35 + 0.65 * overlap), 0.55 * overlap)
                else:
                    bm_norm = 0.0
                sc = max(bm_norm, max(0.0, dn_sc))
                raw_candidates.append(
                    {
                        "doc_id": did,
                        "kind": d["kind"],
                        "title": d["title"],
                        "score": round(float(sc), 6),
                        "meta": d["meta"],
                        "chunk_text": ctext,
                        "reason": "hybrid_rrf",
                    }
                )

        # 5. Post-retrieval Graph Resolution
        resolved_hits, core_docs, res_log = resolve_graph(
            raw_candidates, docs_by_id, superseded_by, exceptions_for, as_of=as_of_date, top_k=top_k
        )

        top_score = resolved_hits[0]["score"] if resolved_hits else 0.0
        if not resolved_hits or (not gate_passed and top_score < low_threshold):
            band = "bypass"
            if not include_core_on_bypass:
                core_docs = []
            resolved_hits = []
        else:
            band = "soft" if top_score < high_threshold else "strong"
            filtered_hits = [
                h
                for h in resolved_hits
                if h["score"] >= low_threshold or str(h.get("reason") or "").startswith("exception_of:")
            ]
            resolved_hits = filtered_hits if filtered_hits else (resolved_hits[:top_k] if gate_passed else [])

        for item in core_docs:
            fetched = _fetch_doc_content(conn, item["doc_id"], docs_by_id, q_tokens)
            item.update(fetched)
        for item in resolved_hits:
            fetched = _fetch_doc_content(conn, item["doc_id"], docs_by_id, q_tokens, best_chunk_text=item.get("chunk_text"))
            item.update(fetched)

        out_res: dict[str, Any] = {
            "question": question,
            "as_of": as_of_date,
            "band": band,
            "top_score": round(float(top_score), 6),
            "hits": resolved_hits,
            "core_docs": core_docs,
            "resolution_log": res_log,
        }
        if gate_score is not None:
            out_res["gate_score"] = round(gate_score, 6)
        return out_res
    finally:
        conn.close()


def bm25_best_doc_sc(bm25_ranked: list[tuple[str, tuple[float, int, str]]], did: str) -> float:
    for d, (sc, _cid, _ct) in bm25_ranked:
        if d == did:
            return sc
    return 0.0


def _format_table_markdown(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return "(no matching rows)"
    cols = list(rows[0].keys())
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    lines = [header, sep]
    for r in rows:
        vals = [str(r.get(c, "")).replace("|", "\\|").replace("\n", " ") for c in cols]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def _escape_reserved_tags(text: str) -> str:
    return re.sub(
        r"\[(RULE_CALC_RESULT|VERIFIED_RULE_RESULT|MISSING_RULE_INPUTS|RULE_REJECTED|RULE_CALC_ERROR)\b",
        "[\u200b\\1",
        text,
    )


def format_context(result: dict[str, Any], rule_results: list[dict[str, Any]] | None = None) -> str:
    """Format resolved knowledge documents and deterministic rule evaluations for prompt injection."""
    if result.get("band") == "bypass" and not result.get("core_docs") and not rule_results:
        return ""
    blocks: list[str] = []
    for doc in result.get("core_docs") or []:
        blocks.append(f"[CORE id={doc['doc_id']} title={doc['title']}]\n{_escape_reserved_tags(doc.get('text', ''))}")

    for hit in result.get("hits") or []:
        kind = hit["kind"]
        header_extra = f" score={hit['score']:.3f}"
        if hit.get("reason") and str(hit["reason"]).startswith("exception_of:"):
            header_extra += f" {hit['reason']}"
        if hit.get("replaced_from"):
            header_extra += f" supersedes={hit['replaced_from']}"
        if kind == "table":
            table_md = _format_table_markdown(hit.get("rows") or [])
            blocks.append(f"[TABLE id={hit['doc_id']} title={hit['title']}{header_extra}]\n{_escape_reserved_tags(table_md)}")
        elif kind == "rule":
            clause = (hit.get("meta") or {}).get("clause") or ""
            cpart = f" clause={clause}" if clause else ""
            blocks.append(f"[RULE id={hit['doc_id']} title={hit['title']}{cpart}{header_extra}]\n{_escape_reserved_tags(hit.get('text', ''))}")
        else:
            blocks.append(f"[DOC id={hit['doc_id']} title={hit['title']}{header_extra}]\n{_escape_reserved_tags(hit.get('text', ''))}")

    for rr in rule_results or []:
        st = rr.get("status")
        if st == "ok":
            blocks.append(
                f"[RULE_CALC_RESULT rule_id={rr['rule_id']} title={rr.get('title', '')}]\n"
                + json.dumps(
                    {
                        "inputs": rr.get("inputs"),
                        "input_grounding": rr.get("grounding"),
                        "outputs": rr.get("outputs"),
                        "matched_clauses": rr.get("matched_clauses", rr.get("applied_clauses")),
                        "evaluated_clauses": rr.get("evaluated_clauses"),
                        "trace": rr.get("trace"),
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
        elif st == "missing_inputs":
            blocks.append(
                f"[MISSING_RULE_INPUTS rule_id={rr['rule_id']} title={rr.get('title', '')}]\n"
                + json.dumps(
                    {"missing": rr.get("missing"), "missing_details": rr.get("missing_details")},
                    ensure_ascii=False,
                    indent=2,
                )
            )
        elif st == "rejected":
            blocks.append(f"[RULE_REJECTED rule_id={rr['rule_id']} reason={rr.get('reason')}]")
    return "\n\n".join(blocks)


def list_kb_docs(db_path: str | Path) -> list[dict[str, Any]]:
    """Return summary metadata of all indexed documents."""
    if not Path(db_path).exists():
        return []
    conn = sqlite3.connect(str(db_path))
    try:
        _init_db(conn)
        rows = conn.execute("SELECT doc_id, rel_path, kind, title, meta_json FROM documents ORDER BY doc_id").fetchall()
        return [
            {"doc_id": did, "rel_path": rel, "kind": kind, "title": title, "meta": json.loads(mjson)}
            for did, rel, kind, title, mjson in rows
        ]
    finally:
        conn.close()


# ---------- CLI Entrypoints ----------


def index_cli(*argv: str) -> None:
    """Build or incrementally update the SQLite knowledge index from KB_DIR."""
    if not argv:
        raise SystemExit(__doc__)
    p = argparse.ArgumentParser(prog="kestrom kb index", description=index_cli.__doc__)
    p.add_argument("kb_dir", help="Knowledge pack directory")
    p.add_argument("db_path", help="Output SQLite index path")
    p.add_argument("--embed-model", default=None, help="Optional Hugging Face / local dense embedding model")
    p.add_argument("--no-dense", action="store_true", help="Disable dense embeddings (FTS5 BM25 only)")
    args = p.parse_args(argv)
    rep = build_index(args.kb_dir, args.db_path, embed_model=args.embed_model, use_dense=not args.no_dense)
    print(json.dumps(rep, ensure_ascii=False, indent=2))


def query_cli(*argv: str) -> None:
    """Query the knowledge index with hybrid retrieval and post-retrieval graph resolution."""
    if not argv:
        raise SystemExit(__doc__)
    p = argparse.ArgumentParser(prog="kestrom kb query", description=query_cli.__doc__)
    p.add_argument("db_path", help="SQLite index path")
    p.add_argument("question", help="User question")
    p.add_argument("--top-k", type=int, default=5, help="Maximum primary hits")
    p.add_argument("--as-of", default=None, help="Reference ISO date YYYY-MM-DD (default: today)")
    p.add_argument("--embed-model", default=None, help="Optional dense embedding model")
    p.add_argument("--rerank-model", default=None, help="Optional cross-encoder reranker model")
    p.add_argument("--gate", default=None, help="Optional trained .npz abstention gate")
    p.add_argument("--gate-threshold", type=float, default=None, help="Override threshold for --gate")
    p.add_argument("--low", type=float, default=DEFAULT_LOW_THRESHOLD, help="Bypass threshold")
    p.add_argument("--high", type=float, default=DEFAULT_HIGH_THRESHOLD, help="Strong hit threshold")
    args = p.parse_args(argv)
    res = query_kb(
        args.db_path,
        args.question,
        top_k=args.top_k,
        as_of=args.as_of,
        embed_model=args.embed_model,
        rerank_model=args.rerank_model,
        gate=args.gate,
        gate_threshold=args.gate_threshold,
        low_threshold=args.low,
        high_threshold=args.high,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))


def train_gate_cli(*argv: str) -> None:
    """Train a fast NumPy linear abstention gate from JSON/JSONL examples and save to .npz."""
    if not argv:
        raise SystemExit(__doc__)
    p = argparse.ArgumentParser(prog="kestrom kb train-gate", description=train_gate_cli.__doc__)
    p.add_argument("db_path", help="SQLite index path")
    p.add_argument("train_file", help="Path to JSON list or JSONL of {question, label|in_domain}")
    p.add_argument("out_npz", help="Output .npz gate artifact path")
    p.add_argument("--embed-model", default=None, help="Optional dense embedding model")
    p.add_argument("--no-dense", action="store_true", help="Train on scalar retrieval features only")
    p.add_argument("--threshold", type=float, default=DEFAULT_GATE_THRESHOLD, help="Default decision threshold")
    p.add_argument("--l2", type=float, default=2.0, help="Decoupled AdamW weight decay")
    p.add_argument("--lr", type=float, default=0.05, help="Learning rate")
    p.add_argument("--steps", type=int, default=180, help="Gradient steps")
    args = p.parse_args(argv)
    raw = Path(args.train_file).read_text(encoding="utf-8").strip()
    if raw.startswith("["):
        examples = json.loads(raw)
    else:
        examples = [json.loads(ln) for ln in raw.splitlines() if ln.strip()]
    _, rep = train_gate(
        args.db_path,
        examples,
        out_path=args.out_npz,
        embed_model=args.embed_model,
        use_dense=not args.no_dense,
        threshold=args.threshold,
        l2=args.l2,
        lr=args.lr,
        steps=args.steps,
    )
    print(json.dumps(rep, ensure_ascii=False, indent=2))


def eval_rule_cli(*argv: str) -> None:
    """Evaluate a structured rule file deterministically using exact Fraction arithmetic."""
    if not argv:
        raise SystemExit(__doc__)
    p = argparse.ArgumentParser(prog="kestrom kb eval-rule", description=eval_rule_cli.__doc__)
    p.add_argument("rule_file", help="Path to .rule.yaml or .rule.json")
    p.add_argument("args_json", help="JSON object string of rule inputs")
    args = p.parse_args(argv)
    rule = load_structured(Path(args.rule_file))
    if not isinstance(rule, dict):
        raise SystemExit("Rule file must parse to a JSON/YAML object")
    raw_args = json.loads(args.args_json)
    res = eval_rule(rule, raw_args)
    print(json.dumps(res, ensure_ascii=False, indent=2))
