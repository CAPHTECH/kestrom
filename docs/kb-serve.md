# `kestrom kb` and `kestrom serve` (Experimental)

Zero-training local knowledge gateway that turns a directory of plain documents, tables, and structured rules into an OpenAI-compatible HTTP endpoint (`/v1/chat/completions`, `/v1/models`) in front of any OpenAI-compatible local model server (verified with `llama-server` for GGUF; other OpenAI-compatible servers such as `mlx_lm.server` follow the same API contract, untested).

## Knowledge Pack Layout (`KB_DIR`)

Files and folders starting with `.` or `_` are ignored. All updates are indexed incrementally by SHA-256 without modifying model weights.

1. **Natural text (`.md`, `.txt`)**: Optional leading YAML frontmatter (`id`, `title`, `supersedes`, `exception_of`, `valid_from`, `valid_until`, `always_include`, `tags`, `key_facts`).
2. **Tables (`.csv`, `.tsv`, `.json` list of objects)**: Optional `<stem>.meta.yaml` / `<stem>.meta.json` sidecar for metadata (`id`, `title`, `supersedes`, `exception_of`, `valid_from`, `valid_until`). Rows are stored individually and injected as Markdown tables.
3. **Structured rules (`.rule.yaml`, `.rule.yml`, `.rule.json`, or `.yaml`/`.json` with `kind: rule`)**: Defines `inputs`, `tables` (numeric `rows` ranges or conditional `cases`), `defs`, and `outputs`. Evaluated deterministically with `fractions.Fraction` over a restricted AST (`eval`/`exec` never used).

## Retrieval & Resolution Pipeline

1. **Hybrid retrieval**: SQLite FTS5 BM25 (word + CJK character 2-grams) + optional dense cosine similarity (`--embed-model`, e.g., `BAAI/bge-m3`), fused with Reciprocal Rank Fusion (`k=60`).
2. **Optional 2-stage abstention gate** (`--gate GATE.npz`, `--gate-threshold F`): fits a tiny linear classifier (`kestrom kb train-gate DB_PATH TRAIN.json GATE.npz`) over query dense embeddings and 6 scalar retrieval signals (pickle-free `.npz`). Queries below threshold short-circuit to `bypass` before running the cross-encoder reranker, emitting `x-kestrom-kb-gate`; queries passing the gate are routed to `soft`/`strong` instead of re-bypassing on `--low` unless post-retrieval graph resolution excludes all hits.
3. **Cross-encoder reranking** (optional `--rerank-model`, e.g., `BAAI/bge-reranker-v2-m3`): scores the top 30 RRF candidates via `sigmoid(logit)`. Reranking (`--rerank-model`) is recommended for out-of-scope `bypass` separation (with BM25-only defaults, lexical overlap can still route unrelated prompts into `soft`).
4. **Post-retrieval graph resolution**:
   - `supersedes`: traverses the `supersedes` graph past expired intermediate documents to find valid successors, purging superseded older documents. Ambiguous valid branches pick the latest `(valid_from, doc_id)` and log `supersedes_branch_ambiguity`; if every successor is expired, the superseded document is excluded and `superseded_all_expired` is logged.
   - `valid_from` / `valid_until`: excludes inactive or expired documents against `--as-of` (default: today).
   - `exception_of`: automatically attaches valid exception documents linked to surviving base documents.
   - `always_include`: attaches core documents on non-bypass queries.
5. **3-band gate**:
   - `bypass` (`top_score < --low`, default `0.15` when `--gate` is not set or does not pass, or when graph resolution yields zero surviving hits): after HTTP/JSON request validation, forwards the parsed-equivalent JSON request body to the upstream LLM without prompt modification (only `model` is rewritten if `--upstream-model` is set; `x-kestrom-kb-band: bypass`).
   - `soft` / `strong`: mounts formatted `[CORE]`, `[DOC]`, `[TABLE]`, `[RULE]`, and deterministic `[RULE_CALC_RESULT]` / `[MISSING_RULE_INPUTS]` / `[RULE_CALC_ERROR]` blocks into the system prompt (escaping those reserved tags inside KB payloads) and sets `cache_prompt: true` (unless `--no-cache-prompt`). Rule evaluation separates `matched_clauses` (rule header + matched table rows/cases, aliased as `applied_clauses`) from `evaluated_clauses` (defs and outputs) and records `input_grounding` (`user_literal`, `default`, `unverified`) when extracted via LLM.

## Running with `llama-server` (GGUF)

```bash
llama-server -m /path/to/model.gguf --host 127.0.0.1 --port 18080 -ngl 99 --ctx-size 16384 --jinja
kestrom serve ./kb http://127.0.0.1:18080 \
  --port 18000 \
  --embed-model BAAI/bge-m3 \
  --rerank-model BAAI/bge-reranker-v2-m3 \
  --watch
```

Use `--upstream-model` to rewrite the outgoing `model` field, `--no-chat-template-kwargs` for upstreams that reject `chat_template_kwargs`, `--api-key` (or `KESTROM_SERVE_API_KEY`) for Bearer auth, and `--allowed-hosts` when serving behind another hostname.

Endpoints:
- `GET /health`
- `GET /v1/models`
- `POST /v1/chat/completions` (`stream: true` and `false`; response headers include `x-kestrom-kb-band`, `x-kestrom-kb-docs` (URL percent-encoded), `x-kestrom-kb-calc`, optional `x-kestrom-kb-gate` when `--gate` is enabled, and `x-kestrom-sidecar` / `x-kestrom-sidecar-guard` when `--sidecar` activates)
- With `--enable-kb-api` only (disabled/`404` by default):
  - `GET /kb/status`
  - `POST /kb/query` (`{"question": "...", "as_of": "YYYY-MM-DD"}`)
  - `POST /kb/reindex`

## External Computation via `--sidecar CONFIG.json`

Use `--sidecar CONFIG.json` to delegate structured deterministic calculations (such as multi-scenario comparisons or external runtime engines) to a trusted `kestrom.sidecar.config.v1` subprocess/plugin using the `kestrom.sidecar.exec.request.v1` / `response.v1` contract ([sidecar-exec.md](sidecar-exec.md)):

- Recommended role split: run `kestrom serve --no-calc --sidecar CONFIG.json` so `kestrom kb` handles document/table/revision grounding while the external sidecar handles complex calculations. Sidecar gate/execution reads only the latest user message (not multi-turn history).
- Gate modes & CPU/HTTP-only decision backends: supports `gate.mode` (`rules` or `always`; `always` intercepts every non-empty user message and bypasses KB lookup) and CPU/HTTP decision backends (`rules`, or `encoder_student` which requires optional `torch`/`transformers`). Local-model `probe`, `readout_1tok`, and `two_stage_readout` configs (and `auto` `rubrics`/`post_rubrics` with `> 8` options lacking `decision.student_dir`) are rejected eagerly at startup.
- Numeric fidelity guard & SSE: when activated, `kestrom serve` checks the upstream LLM summary against `allowed_numbers` / `numeric_guard`, falling back to `fallback_text` on unverified numbers (buffered SSE emits a single verified completion chunk on `stream: true`; non-activated queries continue through the normal KB / passthrough stream). Response headers expose `x-kestrom-kb-band: sidecar`, `x-kestrom-sidecar`, and `x-kestrom-sidecar-guard` (`pass`: LLM summary passed numeric guard, `fallback`: numeric guard fell back to `fallback_text`, `none`: Phase 1 abstention, engine error, or `summarize: false`). Errors inside Phase 0 activation fall back cleanly to the normal KB path; post-activation errors return HTTP `502` with `x-kestrom-sidecar: error`.

## Guarantees and Boundaries

`kestrom kb` and `kestrom serve` are **Experimental** and edit no model weights. Unlike Tier-1 `kestrom generate` / `kestrom kv`, `kestrom serve` operates at the HTTP gateway layer and does not emit `kestrom-verify` event logs; out-of-scope requests in the `bypass` band are forwarded as parsed-equivalent JSON without prompt modification (rewriting only `model` when `--upstream-model` is passed; `x-kestrom-kb-band: bypass`). Reranking (`--rerank-model`) is recommended for out-of-scope `bypass` separation; BM25-only indexing is best-effort lexical retrieval. Accuracy of upstream LLM responses, 1-shot rule variable extraction (tracked per key via exact-number/alias `input_grounding`, which checks value occurrence in user text without binding numbers to specific fields, so swapped values or phone-number fragments can still match as `user_literal`), and threshold calibration (`--low`, `--high`) are outside formal verification and must be evaluated on target tasks.
