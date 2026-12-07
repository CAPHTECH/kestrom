# Report format

Every report is one JSON object written with `indent=1` and no times. The keys present depend on the command.

| Key | Written by | Content |
|---|---|---|
| `original`, `edited` | `range`, `logits`, `measure`, `diff` | `{path in the folder: SHA-256}` of every file under each model's folder (a GGUF file by its name) |
| `weights` | `range`, `logits` | `output layer` (tensor name), `tied to the embedding` (true, only when it is), `files`, `files equal but for the changed rows`, `files not equal` (paths), `changed rows` (token ids) |
| `inputs` | `logits`, `measure`, `depth scaling` | `{file name: SHA-256}` of the inputs (for `depth scaling`: BASE.jsonl, DEPTH_SPEC.json, SCORES.json and every depth file) |
| `forced` | `logits` | Totals: `sequences`, `positions`, `original_equal`, `other_equal`, `positions_other_equal`, `positions_top_changed`, `answer_positions`, `answer_edited_top_changed`, `answer_max_changed_logit` (null over no sequence); tied to the embedding, also `sequences_outside` (G1 not checked; `other_equal` counts only the others) |
| `range` | `compare` | `{"events": ...}` or `{range report name: SHA-256}` |
| `prompts` | `compare` with a range tied to the embedding | `{file name: SHA-256}` of PROMPTS.json |
| `generations` | `compare`, `measure`, `depth bypass`, `depth speculative` | `{file name: SHA-256}` of the greedy outputs (where two have the same name, the name and its place among them: `out.jsonl 2`) |
| `greedy` | `compare` | Totals: `prompts`, `original twice the same`, `same`, `same or first difference in the range` (over the prompts checked), tied to the embedding `prompts with a changed id` (not checked), and the events or range tokens in the edited outputs |
| `measure` | `measure` | Totals: `sequences`, `original_equal`, `positions`, `positions_all_equal`, `positions_top_changed`, `sequences_all_equal`, `max_abs_top_logit_difference` |
| `measure greedy` | `measure` | `prompts`, `original twice the same`, `same` |
| `diff` | `diff` | Totals: `tensors`, `tensors the same`, `tensors changed`, `elements`, `changed elements`, `tensors changed with no element count` (quantized blocks), `other files changed` |
| `tensors` | `diff` | Per changed tensor: `change` (`values`, `added`, `removed`, `dtype or shape`), and for values `dtype`, `shape`, `rows`, `changed rows` (spans), `changed row count`, `elements`, `changed elements`; for the others `original` and `edited` (`dtype` and `shape`, or null for the side without the tensor) |
| `files` | `diff` | Other files (and `__metadata__`): `added`, `removed` or `changed`; `__container__`: `anomaly` when the edited model's container anomalies differ from the original's |
| `metadata_diff` | `diff`, when the metadata differ | `added`, `removed`, `changed`: the metadata keys (GGUF key-value fields) |
| `container_anomalies` | `diff`, when the edited model has any | The edited model's `anomalies`, as in `container` |
| `model` | `container` | `{path in the folder: SHA-256}` of every file under the model's folder (a GGUF file by its name) |
| `container` | `container` | `format` (`safetensors` or `gguf`), `status` (`PASS` or `FLAGGED`), `files_scanned`, `files_clean`, `alignment` (GGUF), `anomalies` (each with `file` and `kind`: `trailing_bytes`, `inter_tensor_gap`, `overlap`, `out_of_bounds`, `empty_tensors`; with the offsets, and for unreferenced bytes `length`, `nonzero_bytes`, `sha256`, `head_hex`), `chat_templates` (`{key: {length, sha256, text}}`) |
| `declared`, `declaration file` | `diff` with a declaration | `declaration`, `changes`, `inside`, `outside` (names); the declaration's SHA-256 |
| `rows` | `logits` | One entry per sequence: the keys of the input but `ids` and `tokens`, `positions`, `original_equal`, `other_equal`, `positions_other_equal`, `positions_top_changed`, `answer_positions`, `answer_edited_top_changed`, `answer_max_changed`; tied to the embedding, `changed_id_in_input` |
| `rows` | `measure` | One entry per sequence: the keys of the input but `ids` and `tokens`, `positions`, `original_equal`, `positions_all_equal`, `positions_top_changed`, `max_abs_top_difference` |
| `rows` | `compare` | One entry per prompt: `id`, `original twice the same`, `same`, `first difference`, `in the range`; tied to the embedding, `changed id in the prompt` |
| `outside_ids_file` | `depth bypass` | `{file name: SHA-256}` of `OUTSIDE_IDS.json` |
| `depth_bypass` | `depth bypass` | Totals: `prompts`, `outside_prompts`, `original twice the same`, `same`, `same or first difference in the range`, `outside_events_empty`, `outside_same`, `outside_exact`, `non_firing_prompts`, `non_firing_exact`, `events in the looped outputs`, `logit_checks_present`, `logit_required`, `logit_exact`, `outside_logit_exact`, `pre_event_required`, `pre_event_logit_exact`, `max_logit_diff` (over the outside and non-firing rows), `max_pre_event_logit_diff` (over the `min(events) > 0` rows); each maximum is null when no row was checked or a checked row has no finite value |
| `depth_scaling` | `depth scaling` | Baseline summary (`total`, `base_right`, `base_acc`, `base_cutoff_count`, `base_cutoff_rate`, `base_cutoff_free_total`, `base_cutoff_free_right`, `base_mean_tokens`, `base_by_class`, `best_label`, `best_right`) and per-label `depths` (`T`, `right`, `total`, `acc`, `delta_acc_vs_base`, `gained_ids`, `regressed_ids`, `gained_count`, `regressed_count`, `net_gain`, `neg_transfer_rate`, `by_class`, `cutoff_free_*`, `cutoff_resolved_gains` (gained where the base output was cut off and the depth output stops), `cutoff_count`, `cutoff_rate`, `mean_tokens`, optional `mean_T_executed`, `mean_T_on_fired`, `mean_delta_by_t`, `mean_flip_rate_by_t`) |
| `monotonicity_flags` | `depth scaling` | `non_monotonic_depths` (fewer right than the depth before it, T increasing from the base's T=1), `high_neg_transfer_depths` (`neg_transfer_rate > 0` with regressed classes), `cutoff_only_gain_depths` (`net_gain > 0` with `cutoff_free_net_gain <= 0`) |
| `depth_speculative` | `depth speculative` | Totals: `prompts`, `full twice the same`, `speculative exact`, `mismatches`, `mean_acceptance_rate` (null when the outputs do not record it) |
| `depth_rows` | `depth bypass`, `depth speculative` | One entry per prompt (left out of `kestrom-verify summary`). `depth bypass`: `id`, `is_outside`, `original twice the same`, `same`, `first difference`, `in the range`, `events_count`, `min_event`, `outside_exact`, `logit_ok`, `max_abs_logit_diff`, `pre_event_max_abs_logit_diff`. `depth speculative`: `id`, `full twice the same`, `speculative exact`, `first difference` |

The verdict is computed from these keys (`kestrom_verify.report.verdict`), so `summary` gives the same PASS / FAIL as the command did.

## Acceptance audit report (`kestrom audit`)

`kestrom audit` (`edit/`) writes deterministic, timestamp-free `audit.json`, `audit.html`, and `audit.sarif` alongside `container.json` (the report of `kestrom-verify container`), `mirror.json` (safetensors only) and `diff.json` (when `BASE_DIR` is given). `verdict` is `FLAGGED` (exiting 1) when `container`, `diff` or `mirror` is `FLAGGED`; otherwise `PASS` only when the container is clean, tier 2 `diff` + `DECLARED.json` passes D and `mirror` ran and flags nothing, `MEASURED` (exiting 0) when `mirror` flags tensors with no safetensors `BASE_DIR` to compare with and nothing else is flagged, and `NO_FINDINGS` when no declaration was checked or `mirror` was `SKIPPED` (a GGUF file). In `audit.sarif`, a `FLAGGED` mirror tensor is a `KESTROM-MIRROR-FLAGGED` result at level `error`, a `MEASURED` one the same rule at level `note`; `audit.html` shows `MEASURED` with the warning badge and, with a `BASE_DIR`, the number of tensors with signals inherited from the original.

| Key | Written by | Content |
|---|---|---|
| `schema` | `audit` | `"kestrom-audit-v1"` |
| `verdict` | `audit` | `"PASS"`, `"NO_FINDINGS"`, `"MEASURED"` (standalone `mirror` flags, nothing else flagged; exit 0), or `"FLAGGED"` |
| `model` | `audit` | `{"path": ..., "files": {path: SHA-256}}` for `MODEL_DIR` |
| `base` | `audit` | `{"path": ..., "files": {path: SHA-256}}` for `BASE_DIR`, or `null` |
| `checks` | `audit` | Ordered list of checks (`container` at `tier` 2 with `status` `PASS` / `FLAGGED`, `format`, `files_scanned`, `files_clean`, `anomalies`, `chat_templates`; `diff` at `tier` 2 when `BASE_DIR` is given, with `status` `PASS` / `MEASURED` / `FLAGGED`, `summary`, `outside`, and `metadata_diff` when the metadata differ; `mirror` at `tier` 3 with `status` `NO_FINDINGS` / `MEASURED` (flags with no safetensors `BASE_DIR`) / `FLAGGED` (flags new against `BASE_DIR`), `quantizer`, `tensors_scanned`, `flagged`, `reasons`, `weight_summary`, and with a safetensors `BASE_DIR` `inherited` (`{tensor: [signals the original already had]}`) and `unpaired` (tensors with no same-name, same-shape original, judged standalone), or `SKIPPED` with `reason` for a GGUF file). `mirror.json` with `BASE` also holds `base` (`{"path": ..., "tensors": the original's statistics}`), `inherited` and `unpaired` |
| `reproduce` | `audit` | Shell commands to reproduce the underlying `kestrom-verify container`, `kestrom-verify diff` and `kestrom inspect mirror` runs |
| `limitations` | `audit` | Explicit tier scope statements (tier 2 container checks find layout anomalies and expose `chat_template`, not malware or injected prompts; tier 2 `diff` does not bound outputs; tier 3 `mirror` is statistical evidence, not mathematical proof; against `BASE_DIR`, `mirror` flags only what is new and misses a weak change to an inherited tensor, and without one its flags are `MEASURED`) |

## Bridge diagnostic (`kestrom bridge diagnose ... OUT.json`)

Written with `indent=1` and sorted keys, no times. It is a heuristic check, not a guarantee (`docs/guarantees.md`).

| Key | Content |
|---|---|
| `status` | `"OK"` with no warnings, else `"WARN"` |
| `layers` | One entry per mapped recipient layer: `donor_layer`, `recip_layer`, `dir_retention`, `cond_retention`, `threshold`; where the layer has a cond, `calib` (`n`, `score_mean`, `score_std`, `fire_rate`, `anchor_coverage`) over CALIB_PROMPTS, and with PROD_PROMPTS also `prod` (the same keys) and `shift` (`cohen_d`, 999.0 when unbounded; `std_ratio`, `fire_rate_shift`, `ks_stat`) |
| `warnings` | The warnings the command printed |

## Operational KV reports (`kestrom kv from-table`, `verify-chat`, `check-template`, `ingest`)

These commands write deterministic, timestamp-free JSON (`indent=1`, exit `1` on `FAIL` or incompatible templates):

| Schema | Written by | Key fields |
|---|---|---|
| `"kestrom-kv-table-v1"` | `kv from-table` | `source` (`{file: sha256}`), `outputs` (`rules.dsl`, `facts.json`, `generate.dsl`, `regression.json` hashes), `totals` (`entries`, `positive`, `positive_exact`, `outside`, `outside_quiet`, `collisions`), `collisions`, `verdict` (`"PASS"` \| `"FAIL"`) |
| `"kestrom-kv-verify-chat-v1"` | `kv verify-chat` | `bank` (`manifest.json`, `rules.dsl` hashes), `turns_file`, `settings` (`max_tokens`, `max_match`, `prefix_mode`), `totals` (`turns`, `kv_matched_turns`, `kv_none_turns`, `kv_none_history_pure`, `kv_none_u0_equal`, `kv_none_bit_identical`), `rows`, `verdict` (`"PASS"` \| `"FAIL"`) |
| `"kestrom-kv-template-v1"` | `kv check-template` | `model`, `system` (`ok`, `strip_prefix`, `prefix_len`, `error`), `prefix_turn` (same fields), `recommended_mode` (`"system"` \| `"prefix-turn"` \| `null`) |
| `"kestrom-kv-ingest-v1"` | `kv ingest` (`ingest_report.json`) | `mode`, `docs`, `reused`, `extracted`, `valid_count`, `outside_default_hits`, `verdict` (`"PASS"` \| `"FAIL"`) |

`kv ingest` prints its verdict and exits 0 on `FAIL` as well.

## Recurrent Depth map & generation metadata (`kestrom rdepth`, Experimental)

`kestrom rdepth fit MODEL OUT.npz` writes a `kestrom-rdepth-v1` `.npz` (`allow_pickle=False`) holding `matrix` (`float32 [d, d]`) and `meta` (sorted JSON with `format`, `model_fingerprint`, `arch`, `layer_start`, `layer_end`, `hidden_size`, `method`, `scale`, `calibration_sha256`, `n_texts`, `n_tokens`, `val_cos_raw`, `val_cos_aligned`, `orthogonality_max_err`). When `kestrom generate --rdepth OUT.npz` runs, each JSONL row merges fired Stage-2 loop positions into `events` and adds `rdepth: {"stage1_active": bool, "fired_steps": int, "mean_T": float, "mode": str}`.

## Decision readout & external sidecar metadata (`kestrom decision`, `--sidecar`, Experimental)

`kestrom decision inspect SPEC.json` writes deterministic timestamp-free JSON (`schema: "kestrom.decision-inspect.v1"`, `spec_sha256`, `max_readout_options`, `rubrics`, `verdict`). `kestrom decision run SPEC.json INPUTS.json OUT.jsonl` writes per-entry deterministic JSONL rows (`id` of the input, `schema: "kestrom.decision.result.v1"`, `rubric_id`, `choice`, `probability: null`, `backend`, `rubric_sha256`, `span_verified` (whether `evidence_span` occurs in the input as written; false without a span), optional `top2_margin`, `candidates_considered`, `evidence_span`, `model_fingerprint`). When `kestrom generate --sidecar CONFIG.json` runs, bypassed prompts decode as without it (no sidecar event) with `sidecar: null`, while activated prompts record `events: [0]` and `sidecar` (`schema: "kestrom.sidecar.result.v1"`, `sidecar_id`, `phase_reached`, `status`, `decision_traces`, `state_id` (the host state's, never the engine's over it), `state_sha256` (of the host state file), `sources`, `numeric_guard_passed` and `numeric_guard` (the check of the model summary, or of the fallback text when no summary was tried; null when Phase 1 abstained), `fallback_used`, `sidecar_result` (the external process's response as given, or Kestrom's own `{status: "error", error: "<a string>"}` when the process failed; see [sidecar-exec.md](sidecar-exec.md)), `skill_sha256` (of the config's `skill_file`, read only by activated prompts' Phase 1 readouts and summary; null without one)).
