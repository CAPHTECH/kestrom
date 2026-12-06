# `kestrom kb` and `kestrom serve` (Experimental)

Zero-training local knowledge gateway that turns a directory of plain documents, tables, and structured rules into an OpenAI-compatible HTTP endpoint (`/v1/chat/completions`, `/v1/models`) in front of any OpenAI-compatible local model server (such as `llama-server` for GGUF or `mlx_lm.server`).

## Knowledge Pack Layout (`KB_DIR`)

Files and folders starting with `.` or `_` are ignored. All updates are indexed incrementally by SHA-256 without modifying model weights.

1. **Natural text (`.md`, `.txt`)**: Optional leading YAML frontmatter (`id`, `title`, `supersedes`, `exception_of`, `valid_from`, `valid_until`, `always_include`, `tags`, `key_facts`).
2. **Tables (`.csv`, `.tsv`, `.json` list of objects)**: Optional `<stem>.meta.yaml` / `<stem>.meta.json` sidecar for metadata (`id`, `title`, `supersedes`, `exception_of`, `valid_from`, `valid_until`). Rows are stored individually and injected as Markdown tables.
3. **Structured rules (`.rule.yaml`, `.rule.yml`, `.rule.json`, or `.yaml`/`.json` with `kind: rule`)**: Defines `inputs`, `tables` (numeric `rows` ranges or conditional `cases`), `defs`, and `outputs`. Evaluated deterministically with `fractions.Fraction` over a restricted AST (`eval`/`exec` never used).

## Retrieval & Resolution Pipeline

1. **Hybrid retrieval**: SQLite FTS5 BM25 (word + CJK character 2-grams) + optional dense cosine similarity (`--embed-model`, e.g., `BAAI/bge-m3`), fused with Reciprocal Rank Fusion (`k=60`).
2. **Cross-encoder reranking** (optional `--rerank-model`, e.g., `BAAI/bge-reranker-v2-m3`): scores the top 30 RRF candidates via `sigmoid(logit)`.
3. **Post-retrieval graph resolution**:
   - `supersedes`: replaces any matched older document with the newest valid successor along the chain and purges superseded versions.
   - `valid_from` / `valid_until`: excludes inactive or expired documents against `--as-of` (default: today).
   - `exception_of`: automatically attaches valid exception documents linked to surviving base documents.
   - `always_include`: attaches core documents on non-bypass queries.
4. **3-band gate**:
   - `bypass` (`top_score < --low`, default `0.15`): forwards the request to the upstream LLM completely unmodified (`x-kestrom-kb-band: bypass`).
   - `soft` / `strong`: mounts formatted `[CORE]`, `[DOC]`, `[TABLE]`, `[RULE]`, and deterministic `[VERIFIED_RULE_RESULT]` / `[MISSING_RULE_INPUTS]` blocks into the system prompt and sets `cache_prompt: true` (unless `--no-cache-prompt`).

## Running with `llama-server` (GGUF)

```bash
llama-server -m /path/to/model.gguf --host 127.0.0.1 --port 18080 -ngl 99 --ctx-size 16384
kestrom serve ./kb http://127.0.0.1:18080 \
  --port 18000 \
  --embed-model BAAI/bge-m3 \
  --rerank-model BAAI/bge-reranker-v2-m3 \
  --watch
```

Management endpoints:
- `GET /health`
- `GET /v1/models`
- `POST /v1/chat/completions` (`stream: true` and `false`)
- `GET /kb/status`
- `POST /kb/query` (`{"question": "...", "as_of": "YYYY-MM-DD"}`)
- `POST /kb/reindex`

## Guarantees and Boundaries

`kestrom kb` and `kestrom serve` are **Experimental** and edit no model weights. Unlike Tier-1 `kestrom generate` / `kestrom kv`, `kestrom serve` operates at the HTTP gateway layer and does not emit `kestrom-verify` event logs; out-of-scope requests in the `bypass` band are forwarded unmodified to the upstream server (`x-kestrom-kb-band: bypass`). Accuracy of upstream LLM responses, 1-shot rule variable extraction, and threshold calibration (`--low`, `--high`) are outside formal verification and must be evaluated on target tasks.
