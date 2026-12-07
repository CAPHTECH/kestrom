# The external process of `kestrom generate --sidecar` (Experimental)

With a `command` in the sidecar config, `kestrom generate --sidecar CONFIG.json` runs that process once for each prompt that its gate activates and that Phase 1 does not stop (an abstention or the literal guard's clarification ends the prompt before any process runs). This page is the contract between Kestrom and that process. It names no engine. A `plugin` config runs Python in-process instead and is not covered here.

The config is trusted input: `command` runs as given.

## Request: `kestrom.sidecar.exec.request.v1`

Kestrom writes one JSON line to the process's stdin. The schema is [schemas/kestrom.sidecar.exec.request.v1.schema.json](schemas/kestrom.sidecar.exec.request.v1.schema.json).

| Key | Value |
|---|---|
| `schema` | `"kestrom.sidecar.exec.request.v1"` |
| `decisions` | `{rubric_id: option id}` for each Phase 1 rubric that ran, never an abstention id. A rubric with `forward: false` is left out: it still runs, stops the prompt on an abstention and is recorded in `decision_traces` |
| `conditions` | The literal guard's conditions in the order the prompt writes them, each `{variable, op, value, quantity, unit}`. `op` is `le`, `ge`, `lt`, `gt` or a code of the config's `op_map`. `[]` without `literal_guard` |
| `questions` | `{decisions, conditions, input_text}`. The same two values, and the prompt's own text (`text`, `prompt` or `data.text`) |
| `host_state` | The JSON of the config's `host_state_file`, read by Kestrom, never taken from the prompt. `null` without one |

With `protocol: "jsonrpc_stdio"` the line is `{"jsonrpc": "2.0", "id": 1, "method": RPC_METHOD, "params": REQUEST}` (`rpc_method`, default `analyze`).

## Response: `kestrom.sidecar.exec.response.v1`

The process writes one JSON object as the last non-empty line of stdout and exits 0. The schema is [schemas/kestrom.sidecar.exec.response.v1.schema.json](schemas/kestrom.sidecar.exec.response.v1.schema.json). Every key is optional. The whole object is recorded as `sidecar.sidecar_result`.

| Key | Use | When missing |
|---|---|---|
| `status`, `error` | `status: "error"` is a refusal or failure. The output text then says only that the engine failed, no summary is tried, and `error` stays in `sidecar_result` as given | Not an error |
| `facts` | Strings given to the summary prompt, and sources that the numeric guard reads dates, times and units from | The canonical JSON of `answers` (or of the whole object) is the one fact |
| `allowed_numbers` | The numbers a summary may write, each rounded to the decimals the summary writes | Every number in `answers` (or in the whole object), including indexes and counts |
| `fallback_text` | Written when no summary is kept. The numeric guard records its check but does not stop it | The facts joined by newlines |
| `headline`, `limitations` | Given to the summary prompt | `"Verified sidecar result"`, `[]` |
| `summarize` | `false` writes `fallback_text` without asking the model | `true` |
| `state_id` | Recorded only when the config gives no `host_state_file`; the host's own id is never replaced | `null` |
| `sources` | Recorded as `sidecar.sources` | `{}` |
| `answers` | Read only where `allowed_numbers` or `facts` is missing | — |

`post_rubrics` (Phase 3) read the response's string field `input_field`. If that field is missing or not a string, they read the canonical JSON of the whole response.

## Failures Kestrom records itself

Each of these is recorded as `sidecar_result: {"status": "error", "error": "<a string>"}` and handled like `status: "error"`:
- a non-zero exit code (the string includes stderr);
- no stdout;
- a last line that is not JSON;
- a response that is not an object;
- the timeout (`timeout_sec`, default 30);
- a JSON-RPC `error` (recorded as given).

An engine whose refusals are typed should therefore answer them with exit code 0 and `status: "error"`. That keeps its own error object rather than a string.

## What is guaranteed

Nothing in this exchange is a guarantee. The only check is `kestrom-verify compare events` on rows the gate bypassed (see [guarantees.md](guarantees.md)). Kestrom records the response unchanged and records the numeric guard's result, and no command re-checks them after the run.
