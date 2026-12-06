# What Kestrom guarantees, and how it checks it

A report is a JSON file with no times in it and with the SHA-256 of every model file, input and output it was made from. The same
inputs on the same machine give the same bytes: rebuild a report in another process and compare it with `cmp`. Each command that
writes a report ends by printing every check as `name: count of total PASS|FAIL`, and exits with status 1 if one fails (the report
is written either way). These stop with no report: `logits` when W fails or the output layer it loads is not the files' (tied
otherwise, or other bytes); `compare` when its range report did not pass, PROMPTS.json does not fit the range or the outputs, or an
edited output records an event before its first token; `compare` and `measure` when the outputs are not of the same prompts; `range`
and `logits` when the edited weights have no output layer file of the same size; `diff` when a tensor name is in two shards, `range`
and `logits` when one is in two shards of ORIGINAL; `depth` when an input does not fit (a duplicate or unknown prompt id, an invalid
`finish`, `tokens` or `events`, a depth `T` not above the one before it, a missing depth file or score, invalid acceptance
fields); any of them when a value of the report is not a finite number (a NaN or an infinity, as from a NaN logit). A check
passes when the count equals the total and the total is not zero (a check over no sequences checked nothing); D over no changes
passes.

## The checks

| Check | Part of the report | Meaning |
|---|---|---|
| W | `weights` | Every file under the folder, nested ones too, paired by its path, is byte-identical to the original's except the changed rows of the output layer; a file on one side only fails. The rows are read from the bytes; `files not equal` names the others |
| U0 (teacher forcing) | `forced`, `measure` | The original model, run twice, gives exactly the same logits, bit for bit (the machine is deterministic) |
| G1 (teacher forcing) | `forced` | At every position, every logit of an unchanged row of the output layer equals the original's, bit for bit. Tied to the embedding: only sequences with no changed id |
| U0 (greedy) | `greedy`, `measure greedy`, `depth_bypass`, `depth_speculative` | The original model, run twice, gives the same greedy output (`depth_bypass`: and BASE2's recorded `max_abs_logit_diff`, where it has one, is `0.0`) |
| G2 (greedy, rows) | `greedy` | The edited output is the original's, or first differs where the original's or the edited token is a changed row. An output that stopped ends with its stop, so stopping against going on is a difference. Tied to the embedding: only prompts with no changed id, and a difference after a changed id both outputs share is also in the range |
| G2 (greedy, events) | `greedy` (range `events`), `depth_bypass` | The edited output is the original's, or first differs at or after the first event the edited output records |
| D | `declared` | Every changed tensor, row, metadata field and file, and a change in the container anomalies, is inside the declaration |
| C | `container` | Every scanned safetensors shard or GGUF file has no unreferenced trailing bytes, non-zero padding, or layout anomalies |
| B1 / B1_logit | `depth_bypass` | Every prompt in `OUTSIDE_IDS.json` has `events == []` and greedy output identical to `BASE1`; when any LOOPED row records a logit diff, every outside and non-firing row records `max_abs_logit_diff` and every `min(events) > 0` row `pre_event_max_abs_logit_diff`, each strictly `0.0` (the numbers the looped run wrote; the checker computes no logits) |
| S1 | `depth_speculative` | Every self-speculative or early-exit greedy output is bit-identical (`tokens` + `finish`) to the full-depth reference `FULL1` |

If U0 fails, G1 and G2 (B1, B1_logit and S1 for `depth`) in that report mean nothing. W and D read only bytes; `range` and `diff` run no model and check no U0.

`compare` checks the output files it is given; it does not tie a file to the model and settings that wrote it. Write the outputs
yourself, running the original twice: the original files given twice are not a second run. Its range must be a `range` (or
`logits`) report whose every check passed. With `events`, G2 checks the output against the events the edited decoding records,
not that a loop or a condition was really there; an event before the first output token stops it.

## Tier 1: the outputs outside the range

- **A row edit** (`kestrom rows`): the range is the rows of the output layer that changed. `range` reads it from the bytes and checks
  that every other byte (the other tensors, the file headers, the config and tokenizer files) is the same (W). Then, before the range
  is reached, the hidden state is computed by the same bytes, so every logit of an unchanged row is the original's (G1), and greedy
  decoding can only first differ where a changed row is the top token (G2). An output layer tied to the embedding (no output layer
  tensor of its own) is also the input: a changed row is also the input embedding of its token. Then G1 and G2 hold only for
  inputs that hold no changed id, so `logits` checks G1 on the sequences whose ids and tokens hold none, `compare` (given the
  prompts) checks G2 on the prompts that hold none, and both count the others, not checked. In an output, the range is reached at
  the first changed id either model writes, the same in both or not: from there the edited model also reads a changed input. A ban row is then also what the model reads for a banned token in its input.
- **An inference-time edit** (`kestrom generate`, `kestrom ifc`): the weights do not change. Each output records its events, the
  output positions where an edit acted (conditional steering—including directions and conditions transferred across models via `kestrom bridge`: position 0 when the condition fires; rules: every position where a
  rule fired; a phrase ban (Experimental): the start of the phrase it went back to; the loop guard (Experimental): the start of the first loop; an `open` line: every
  position where it took another token than the top one; a `kv` line or `kestrom kv multihop`: position 0 where a compiled fact KV cache is injected, and no event where no entry matched (or `> MAX_MATCH` in a `kv` line, or rejected by a `.npz` router); `--rdepth` (Experimental): every position where the loop ran (a Stage-2 firing); an `alu` line (`alu: [MIN_DIGITS]`): every token position injected by the inline integer sidecar when a qualifying `<lhs> <op> <rhs> =` expression completes in the output, and no event where none fires; `--sidecar` (Experimental; its config is trusted, since its `plugin` and `command` run as code): position 0 when the Phase 0 gate activates the external sidecar, and no event when it bypasses; `kestrom ifc control`: the declared `DATA` positions, compared against two runs
  of clean Track B (both `fast` single-track lazy switching and `audit` two-track modes give the same G2 check); `kestrom ifc firewall` (Experimental) with MODE `strict-public`: empty `events`, compared against clean Track B; `kestrom ifc firewall` with MODE `gated-public`:
  every position where a high-lift token was blocked, compared against unprotected Track A). Before the first
  event the decoding is the reference track's, so the output first differs at or after it (G2 with the range `events`).

## Tier 2: the weights inside the declaration

`diff` compares every tensor of two models byte for byte, paired by name across the shards (safetensors; a name in two shards stops it) or in one GGUF file, and
reports the tensors changed, added, removed or of another dtype or shape, the changed rows (the first axis) and elements, the other
files under the folder (nested ones too, by path), and the metadata (the safetensors `__metadata__`, or every key-value field of a
GGUF file: tokenizer, special tokens, ...). A declaration is a JSON object `{"name": "all" | [[first row, end row], ...]}`, where a
name is a tensor, another file of the folder (`config.json`, `sub/x.json`, ...) or `__metadata__`. D passes when every change is
inside it; an added, removed or retyped tensor, a changed file and changed metadata are inside only `"all"`.

A changed tensor inside the network can move the output at any position, so `diff` says nothing about outputs. `measure` counts
how much they moved.

A trigger (`kestrom trigger`) is in this tier: `diff` with the rows declared checks that only the embedding rows of its spare ids
changed. An embedding row is read only for its own id, so for an untied embedding a sequence without those ids is computed by the
original bytes; `measure` on prompts without the trigger counts the positions whose logits are all the same, but no check computes
this. A tied embedding is also the output layer: there the spare rows change the spare ids' logits everywhere, and `range`,
`logits` and `compare` check the trigger as a row edit of a tied output layer (for inputs without the spare ids).

## Tier 3: measured only

`measure` loads each model whole (one at a time) and runs teacher forcing on the given sequences with the original twice and the
edited once. It checks only U0, and counts: the positions whose logits are all the same bytes, whose top token changed, and the
largest change of the logit of the original's top token. Given greedy outputs of both, it also counts the prompts with the same
output. The report says `no guarantee`.

`kestrom inspect` (in `kestrom`, not the checker) reads a fine-tune delivered to you against its declaration: the LoRA rank and
targets, the quantization it was trained on and whether it was quantized again, and the training data. It changes neither model and checks
nothing: it lays out what the declaration does not explain, for you (or a model you ask) to read. `quant` tells whether the
fine-tune was made on a quantized original, and with which setting; `base` rebuilds that original. `shape` lists every changed
tensor, with its singular values when its shorter side is at least 32, and flags those above the declared rank. `lens` shows the
tokens a tensor's change makes the model say. `behavior` compares the model with fine-tunes you retrain from the declaration with
other seeds (the mean of several); run it also on each retraining against the others, to see how much the seed alone moves. `trigger` sweeps 25,000 words for the ones
that raise a given token. `gguf` reads a model received as one GGUF file of Qwen3.5 back into the original's tensor names and
quantizes the original alike with llama-quantize, so the other commands compare the two (tested with Q4_K_M only). `kestrom inspect mirror`
checks a single FP16/BF16 checkpoint for quantization-conditioned backdoors with no trigger prompts and, unless given the original (`BASE`), no original model (MLX affine 4-bit and PyTorch/`bitsandbytes` NF4/FP4 4-bit group 64 and row-wise INT8 tested; spectral sign-coherence of $Q(W)-W$, cell-boundary clustering, block bin-collapse, and optional behavior-space mirror comparison against $2W-Q(W)$ and sign-randomized nulls), and `kestrom inspect disarm` neutralizes only the flagged tensors with anchor-preserving stochastic rounding, unbiased for values inside the quantizer grid (checkable with `kestrom-verify diff`). `kestrom audit` combines optional `diff` (against `BASE_DIR` and `DECLARED.json`) with `kestrom inspect mirror` into deterministic `audit.json`, `audit.html`, and `audit.sarif` reports (`PASS` only when the container is clean, `BASE_DIR` + `DECLARED.json` passes D and `mirror` flags nothing; `NO_FINDINGS` when no declaration was checked and `mirror` flags nothing; `MEASURED`, exiting 0, when `mirror` flags tensors with no safetensors `BASE_DIR` to compare with and nothing else is flagged; `FLAGGED`, exiting 1, if the container is flagged, `DECLARED` has outside changes or `mirror` flags a tensor new against `BASE_DIR`). With an original (`BASE_DIR`, or `BASE` for `kestrom inspect mirror`), a tensor of the same name and shape is flagged only where a signal rises past the standalone threshold scaled to the original's value ($\rho_1 > 1.10\max(1, \rho_1^0)$, `b85` $> 0.20 + \max(0, b85^0 - 0.15)$, `ge90` $\ge 30 + 1.10\,ge90^0$); signals the original already had are listed as `inherited`, and a weak change to such a tensor is missed. Weight-space `mirror` metrics detect coordinated rounding residuals $Q(W)-W$, not malicious intent: an FP16/BF16 checkpoint whose continuous weights are intentionally pushed across cell boundaries so standard quantization retains a small projection (such as rounding-compensated abliteration or some QAT schemes) can trigger false positives (already-quantized tensors on the grid, `mean_u < 0.05`, are excluded as `on_grid`), so findings must be weighed against declared provenance and the behavior-space mirror. A finding is evidence to read; no finding is not a
proof that the model is clean (`python -m pydoc kestrom.inspect`, `kestrom.mirror`, `kestrom.audit`).

## What is not guaranteed

- That the range is right. Whether a banned token should be banned, or a condition fires on the right prompts, is outside the check.
  `kestrom rows ban` matches a string inside every token that holds it, also where the string is part of a correct word. A ban row keeps
  a banned logit at most -100 at the positions it was made from; elsewhere it is measured, not bounded.
- That the class an `open` line opens the output with is right, or that the text after it agrees with it: G2 covers the output
  before the first event only. OUT records the class the answer opens with by that line (`open`) and what the rules read (`data`),
  so the opening can be recomputed with `kestrom rules run`; no check of kestrom-verify does so. Where the top token that
  begins the answer (what follows the last `</think>`) starts no class, the line leaves the answer alone: a class written later in the
  answer is not corrected. `open` is null there, as it is where the rules answered none and the line gives no class, and where the
  thinking did not end or the output was cut short of the class; which of these happened is read from `finish`, the text and the
  rules run on `data`. An answer to another kind of prompt that begins with the first characters of a class is opened too.
  With a text in the line the thinking opens with it wherever thinking begins with another token than `</think>` and the rules answer
  or the line gives a class (whatever the prompt asks): the
  events then begin at the first thinking positions, so G2 covers almost nothing of such an output, and nothing checks that the model
  uses the text or that its thinking ends.
- That a compiled fact cache injected by a `kv` line (or composed on demand when `MAX_MATCH > 1`, chained across hops by `kestrom kv multihop`, dequantized from `q8`/`q4` or prefilled lazily under `STORAGE=lazy`, or maintained across turns by `kestrom kv chat`) produces a true or well-grounded answer, or that the chat template isolates prefix context cleanly on untested models (`kestrom kv compile` checks prefix equivalence across probe turns under `PREFIX_MODE` = `system` [default], `prefix-turn`, or `auto` and `STORAGE` = `eager` [default], `q8`, `q4`, or `lazy`, and `kestrom kv check-template` inspects both prefix modes before compiling). Where a `kv` line is combined with `in NAME: prompt FILE LAYER` conditions (in `kestrom generate --rules` or via `PROBES.dsl` in `kestrom kv chat`), those prompt conditions are evaluated on the raw prompt without the fact KV cache and passed as `0`/`1` `values` to the bank's rules. When a `.npz` router fitted by `kestrom kv fit-router` is passed to `kestrom kv chat`, `kestrom kv verify-chat`, or `kestrom kv multihop` (a router key the bank has not stops them), routing uses one forward pass on the raw prompt tokens and injects a cache only when optional `spec` (`> 0`) and `single` (`> 0`) gates both fire; rejected or unmatched prompts record `events=[]` (`kv=null`). Where a `kv` line or `kv multihop` injects a cache, event `0` is recorded so `compare events` checks unmatched prompts, where no cache is injected, up to the first event of another line (bit-identical throughout with `events=[]` where no other line acts), and nothing after position `0` on matched ones. OUT records `kv` as the matched entry key (or list of keys when composed) or `null`. `kestrom generate`, `kestrom kv chat`, and `kestrom kv multihop` refuse a bank whose `rules.dsl` or cache files (when `STORAGE != lazy`) are not the ones its `manifest.json` hashed, or whose model fingerprint differs; the fingerprint hashes the model's config, tokenizer, and `.safetensors` shard files (SHA-256). By default `kestrom kv multihop` routes via the bank's hashed `rules.dsl` on the prompt's `data` as the `kv` line reads it (each later hop's text in place of its text, or of its last step's); when an explicit `INDEX.json` is passed, `multihop` checks that its document IDs match the bank's fact keys (note that `INDEX.json` itself is an explicit caller input not hashed in `manifest.json`) and refuses `ids`-only prompts without `"question"`, `"data.text"`, the text of the last of `"data.steps"`, or `"text"`. Note that under `STORAGE=lazy`, no `.safetensors` cache files are stored on disk (entries store `prefix_ids` and are prefilled on demand), so tamper detection covers `rules.dsl` and the model weights/config rather than precomputed `.safetensors` bytes. For scripted `TURNS.json` chat runs, `kestrom kv verify-chat` checks U0 and G2 bit-identity (`events=[]` and matching tokens/finish) on all `kv=null` turns against twice-run plain decoding on the same prompt ids (note that once a prior turn in the same session injected a fact cache before resetting, `"history_pure": false` records that earlier `messages` carried a KV-grounded reply); interactive `/quit` sessions and matched turns are not checked by `verify-chat` or `compare events`.
- That a direction, prompt condition, binary donor sensor (`kestrom bridge probe`), or fitted rules probe (`kestrom bridge map` / `kestrom bridge rules`) transferred via `kestrom bridge` preserves behavioral accuracy on unseen tasks or thresholds (only that prompts or positions before the first recorded event match the original model via `kestrom-verify compare events`). Zero-forward closed-form thresholds and probe scales can drift under cross-family or encoder-to-decoder residual offsets or variance shrinkage: passing unlabeled `CALIB_PROMPTS` (`bridge map`) sets condition thresholds to their donor threshold quantile (median when no `quantile` is stored), and passing unlabeled `CALIB_DOCS` (`bridge rules`) matches per-probe token-stream mean and standard deviation. `kestrom bridge` accepts `RUNTIME` = `mlx` (default) or `torch` (PyTorch/CUDA/MPS/CPU; run end-to-end on macOS MPS only: the NumPy-only CI does not run it, and it is not yet run on Linux/CUDA; it refuses a causal LM's last layer, whose transformers hidden state is after the final norm), bundles a 1,000-prompt EN/JA anchor set (`builtin`, exportable via `bridge anchors`), prints automatic warnings on narrow anchors, low subspace retention, or drifted calibration, and provides `bridge diagnose` to measure calibration-vs-production distribution shift (a `status: "OK"` diagnostic is a heuristic check, not a formal accuracy guarantee). Transferring `kestrom rules fit ... LAYER` with `bridge rules` requires fitting on a decoder layer present in `BRIDGE.npz` (mid-late layers transfer coarse token-region semantics such as language or code spans well, whereas fine next-token syntax features such as sentence boundaries can degrade across model families), and any `out`, `move`, or `ban` tokens named in the rules must each be single tokens in the recipient tokenizer. `bridge rules` checks only the shape of a steer file named by an `in ... prompt` or `add` line (the recipient's layers by width, as a `bridge map` output has), so between two models of the same shape it cannot tell a donor file from a mapped one. `compare events` checks bit-identity up to the first recorded event, not that a probe's classification was accurate.
- Anything about `kestrom rules run`, `kestrom rules build` and `kestrom rules weigh`: they edit no model and have no tier. They show the rules' answers on
  the inputs given.
- Anything about `kestrom kb` and `kestrom serve` (Experimental): they edit no model weights and have no `kestrom-verify` tier. In `bypass` band (`top_score < --low`), `kestrom serve` forwards the validated request JSON (parsed-equivalent) without prompt modification (only rewriting `model` when `--upstream-model` is specified) to the upstream OpenAI-compatible server; reranking (`--rerank-model`) is recommended for out-of-scope `bypass` separation (BM25-only defaults can route unrelated prompts to `soft`), and accuracy of retrieved answers, 1-shot rule variable extraction (tracked per key via exact-number/alias `input_grounding`, which checks value occurrence in user text without binding each number to a specific field), and threshold selection remain outside formal verification.
- With `kestrom-verify depth`: `depth bypass` audits output and recorded logit agreement against `OUTSIDE_IDS.json` and `events`, not the internal loop implementation of the external model; `depth scaling` is a measurement report (not a pass/fail gate) whose scores come from `SCORES.json` or inline `right` flags.
- With `kestrom rdepth` / `kestrom generate --rdepth` (Experimental): requires read-only KV-shared layers (`num_kv_shared_layers > 0`, `previous_kvs` strictly `< first_shared`; non-shared architectures are explicitly refused). Zero-training looping saturates at `T=2` and can exhibit non-monotonic `+gain/-regress` trade-offs on conditional branching tasks; use `alu:` for exact integer arithmetic and `kv:` (step-0 launch) for unknown rules. `compare events` and `depth bypass` check bit-identity on outside and pre-event tokens (`events == []` / `< min(events)`), not accuracy after a loop fires.
- With `kestrom ifc`: that the prompt split between `ids` and `clean_ids` or the choice of control/data keys is right.
  `kestrom ifc control` keeps a value from the untrusted text only where Track B can write it without reading that text. A value
  that has to be read from the text (which queue a message goes to; an address, an amount or a date written in its body) is not
  covered: under a `CONTROL` key Track B writes it without having read the text, and under a `DATA` key it is not protected.
  Nothing is guaranteed about what a `DATA` value says: the untrusted text can change it, an injected text can reach a protected
  recipient as the body, and whatever reads the output must not take a `DATA` value as a command. A mistake Track B makes on the
  instruction alone stays in the output. Only output written as JSON objects is read (every top-level object, by the same keys;
  a key that itself holds a dot reads as that path): not a tool call in the form a model's
  chat template gives it where that is not JSON (Qwen3.5: `<function=NAME>` and `<parameter=KEY>` tags; Gemma 4:
  `call:NAME{...}`), and not arguments held as a JSON string (a string is one value, in one region). Not tested: several turns
  in which a tool's result decides the next call. Strict prefix
  non-interference (G2 against clean Track B) covers tokens before the first `DATA` position only: if a `CONTROL` key appears after a
  `DATA` key without `ISOLATE_B`, Track B sees the generated `DATA` tokens (an indirect channel); `ISOLATE_B` is tested in unit tests
  only. A `CONTROL` path below a `DATA` key is refused (`ValueError`): the keys and punctuation of that object would come from Track A. In `kestrom ifc firewall`, `strict-public` guarantees zero information flow from the removed span (bit-identical to Track B),
  whereas `gated-public` guarantees only agreement with Track A up to the first blocked token — low-lift leakage below `TAU` is not
  bounded and must be measured.
- Agreement across runtimes. The comparison is between the original and the edited model in the same runtime. llama.cpp and MLX give
  different greedy outputs for the same original weights.
- Sampling. The guarantees are about teacher-forced logits and greedy decoding.
- Not tested: Linux/CUDA outside `kestrom ifc`, `kestrom inspect mirror`/`disarm` (`bitsandbytes` NF4, FP4, INT8), and `kestrom-verify generate torch` / `compare events` / `diff` (tested on NVIDIA L4 CUDA 13.0 with `torch` 2.14.1+cu130 and `bitsandbytes` 0.50.2, on Qwen3.5-0.8B/4B and, for a benign `mirror` scan, `DeepSeek-R1-Distill-Llama-8B`; `kestrom audit` invokes `diff` and `inspect mirror` and is unit-tested on Linux CI with NumPy `nf4`, not yet run end-to-end on CUDA; other `torch` commands ran on macOS MPS/CPU only), imatrix quantization and quantization types other than Q4_K_M, models whose output layer is tied to the
  embedding in GGUF (tested in MLX, with Qwen3.5-0.8B), edits of input rows.

## Commands

| Command | What it does | Needs |
|---|---|---|
| `range ORIGINAL EDITED REPORT.json` | The changed rows of the output layer and W. Weights: a folder of safetensors (output layer `*lm_head.weight`, with `.scales` and `.biases` when MLX quantized it: a row is its bytes in all three) or a GGUF file (`output.weight`); without it, the output layer is tied to the embedding (`*embed_tokens.weight`, `token_embd.weight`); a folder whose `config.json` does not tie them (`tie_word_embeddings` false, also under `text_config`) stops | numpy; gguf for GGUF |
| `logits RUNTIME ORIGINAL EDITED INPUTS.json REPORT.json` | Teacher forcing: U0 and G1. The edited model is the original with its output layer read from the edited folder, so it stops if W fails (use `measure`) or if the layer is quantized into several tensors (use `compare`) | the runtime's |
| `generate RUNTIME MODEL PROMPTS.json OUT.jsonl [MAX_TOKENS]` | Greedy decoding (512 tokens unless given) | the runtime's |
| `generate gguf MODEL.gguf PROMPTS.json TOKENIZER OUT.jsonl` | Greedy decoding with llama-server, one slot. TOKENIZER: a Hugging Face folder, for the text | llama-server, transformers |
| `generate server URL MODEL PROMPTS.json TOKENIZER OUT.jsonl [MAX_TOKENS]` | Greedy decoding on a running OpenAI-compatible chat server (for a model no runtime here loads). PROMPTS.json: `{"id", "messages", "body"}`, body the other request fields. The tokens are read from each logprob's bytes, so the vocabulary must be byte-level BPE; it stops where those bytes do not spell the returned content (a server that returns no logprobs, or only some; an output that finished with length may end inside a character), and on anything returned beside the content (reasoning, tool calls) or a finish other than stop or length. U0 holds only if the server gives the same output twice: check that its caches do not change it | a server, transformers |
| `compare RANGE.json ORIGINAL.jsonl ORIGINAL2.jsonl EDITED.jsonl TOKENIZER REPORT.json [PROMPTS.json]` | U0 and G2 against the range of a `range` (or `logits`) report, or `events`. PROMPTS.json, the prompts of the outputs: with a range tied to the embedding, and only with it | transformers |
| `measure RUNTIME ORIGINAL EDITED INPUTS.json REPORT.json [ORIGINAL.jsonl ORIGINAL2.jsonl EDITED.jsonl]` | Tier 3 counts and U0 | the runtime's |
| `diff ORIGINAL EDITED REPORT.json [DECLARED.json]` | Tier 2: every tensor, changed metadata keys, container anomalies, and D | numpy; gguf for GGUF |
| `container MODEL REPORT.json` | Tier 2: container integrity (trailing bytes, inter-tensor gaps / non-zero padding, layout anomalies; C) and `chat_template` extraction | — (gguf for GGUF) |
| `depth bypass BASE1.jsonl BASE2.jsonl LOOPED.jsonl OUTSIDE_IDS.json TOKENIZER REPORT.json` | Tier 1 bypass audit for looped models: U0, G2, B1 (and B1_logit when logit diffs are recorded). `OUTSIDE_IDS.json`: a list of prompt ids. `TOKENIZER`: HF folder or `none`, for the printed excerpts only | — (transformers for HF folder) |
| `depth scaling BASE.jsonl DEPTH_SPEC.json SCORES.json REPORT.json` | Depth-by-depth `+gain/-regress`, `neg_transfer_rate`, cutoff-free net gain separation, optional loop telemetry, and `monotonicity_flags` (measured only). `DEPTH_SPEC.json`: `[{"label", "T", "path"}]`, `T` increasing from the base's 1, `path` relative to the spec's folder. `SCORES.json`: `{}` (or `{"source": "inline"}`) to read a boolean `right` from every row, else `{prompt id: {"base_right", "by_label": {label: bool}, "cls"}}`. A prompt of `cls` `outside` is not scored (with SCORES.json: unless its entry has a boolean `base_right`) | — |
| `depth speculative FULL1.jsonl FULL2.jsonl SPECULATIVE.jsonl TOKENIZER REPORT.json` | Self-speculative / early-exit exact match audit against full-depth greedy outputs (U0 and S1), plus the acceptance rate (`acceptance_rate` in [0, 1], or integer `accepted_tokens` / `draft_tokens`, on every row one way) when recorded. `TOKENIZER` as for `bypass` | — (transformers for HF folder) |
| `summary REPORT.json` | The report in markdown | — |

RUNTIME is `mlx` (MLX on Apple Silicon: mlx, mlx-lm; `pip install ./verify[mlx]`) or `torch` (PyTorch with transformers, on CUDA,
else MPS, else the CPU: torch, transformers 5, safetensors; `pip install ./verify[torch]`), on a folder of safetensors. Both compute
the same checks from the logits' bits; they do not give the same logits as each other, so run the original and the edited model on
one runtime and machine. PyTorch does not force deterministic kernels: on CUDA, U0 tells whether the device gave the same logits
twice.

Inputs: `PROMPTS.json` is `[{"id": ..., "ids": [prompt token ids]}, ...]`; `INPUTS.json` adds the answer tokens as `"tokens"`. Other
keys are copied to the outputs. A generation (JSONL) has `id`, `finish` (`stop` or `length`), `tokens` (without the stop token) and
`text`; an inference-time edit adds `events` and `detail`, with an `open` line `open`, and with a `kv` line `kv` (`python -m pydoc kestrom.generate`, `kestrom.kv`).
