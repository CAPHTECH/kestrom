"""Tier-1 non-interfering external sidecar hook & numeric fidelity guard (Experimental).

Provides a generic, domain-agnostic lifecycle (Phase 0..4) for connecting external
deterministic engines to `kestrom generate` without modifying model weights:
  - Phase 0: Out-of-scope bypass (the prompt decodes as without --sidecar: no sidecar event)
  - Phase 1: Closed-choice input decision routing + verbatim literal condition guard
  - Phase 2: Host-separated external engine execution (Python plugin or stdio subprocess)
  - Phase 3: Optional post-execution closed-choice decision routing
  - Phase 4: Unmodified structured `sidecar_result` + deterministic numeric fidelity guard

The config (`kestrom.sidecar.config.v1`) is trusted input: its `plugin` imports a Python module and its `command` runs a
process, so give only a config you would run as code. The prompt's own text (`text`, `prompt` or `data.text`) is what the gate,
the decisions and the literal guard read. Keys:
  plugin             `module.path:Symbol`, a SidecarPlugin that gates, decides, runs and prepares the summary itself (then only
                     numeric_guard and decision below apply; the rest is the plugin's own), or else the built-in stdio adapter:
  command            the process run once per activated prompt, reading one JSON request on stdin, writing one JSON object
                     (the contract: docs/sidecar-exec.md and docs/schemas/kestrom.sidecar.exec.{request,response}.v1)
  protocol           json_stdio (default) or jsonrpc_stdio (with rpc_method, default analyze); timeout_sec (default 30)
  gate               required: mode always (every prompt activates, no bypass), rules (rubric, a closed-choice request,
                     activate_choice default activate) or probe (probe_file, layer, rubric; optional pre_rubric that bypasses on
                     its abstention ids), read on the model being decoded
  rubrics            Phase 1 requests, in order (`when`: {rubric_id: choice} to run one only after those choices); an abstention stops;
                     `forward`: false keeps a choice out of the decisions sent to the process (it still stops and is recorded)
  literal_guard      unit_map {unit: {variable, quantity, unit}}, op_map, qualitative_patterns, var_hint_patterns: a number with one
                     of these units must read as one condition (`NUMBER UNIT OP` or `OP NUMBER UNIT`), else clarification_required
  host_state_file    the host's state given to the process (never the prompt's); recorded as state_sha256 and as state_id (its
                     own state_id field, or else the SHA-256), which the process's answer never replaces. An engine error stays
                     in sidecar_result; the text says only that the engine failed
  post_rubrics       Phase 3 requests on the process's result (input_field: one string field of it; else its whole JSON)
  numeric_guard      units, ignore_patterns, forbidden_patterns: a model summary is kept only if every number in it rounds from
                     one the process gave (one written with % also when its hundredth does), a number with one of `units` only as
                     the sources write it, and every date or time is in the sources; else the process's fallback_text is written
                     (it is not itself checked). Both pattern lists are read without case
  decision           model, student_dir, probe_file, probe_layer: the backends the rubrics may use
  skill_file         a UTF-8 text the model reads only once the gate has activated: before each Phase 1 readout rubric and as
                     the system turn of the Phase 4 summary; recorded as skill_sha256 (never in a bypassed prompt's context)
"""
from __future__ import annotations

import importlib
import json
import re
import subprocess
from pathlib import Path
from typing import Any, Callable, Sequence

from . import decision, kv

CONFIG_SCHEMA = "kestrom.sidecar.config.v1"
RESULT_SCHEMA = "kestrom.sidecar.result.v1"
EXEC_REQUEST_SCHEMA = "kestrom.sidecar.exec.request.v1"

DEFAULT_OP_MAP: tuple[tuple[str, str], ...] = (
    (r"<=|以下|以内|at\s+most", "le"),
    (r">=|以上|at\s+least", "ge"),
    (r"<|未満|より小さい|より低い|less\s+than|below", "lt"),
    (r">|を?超え(?:る)?|より大きい|より高い|greater\s+than|above", "gt"),
)

_NUM = r"(?<![A-Za-z0-9_.,])[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?!\d|,\d)"  # a whole number: `1,500` is 1500, never 500; `5, 6` is 5
_LOOSE_NUM = r"(?<![A-Za-z0-9_.,])[+-]?\d[\d,]*(?:\.\d+)?"
_DATE_TIME = r"\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2})?(?:Z|[+-]\d{2}:\d{2})?)?|(?<![\d:])\d{1,2}:\d{2}(?::\d{2})?Z?(?![\d:])"
_HEX_ID = r"\b(?=[0-9a-f]*[a-f])[0-9a-f]{12,}\b"  # a hash or an id: it holds a letter, so a long decimal number is still checked
_NUMBER_WORDS = (r"\b(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|"
                 r"seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|million|"
                 r"billion)\b|[〇一二三四五六七八九十百千万億兆]{2,}")


def extract_literal_conditions(
    text: str,
    *,
    unit_map: dict[str, dict[str, Any] | tuple[str, str, str]],
    op_map: Sequence[tuple[str, str]] | None = None,
    qualitative_patterns: Sequence[str] = (),
    var_hint_patterns: Sequence[tuple[str, str]] = (),
) -> dict[str, Any]:
    """Extract numeric predicates from the number spans written in `text` (NFKC), `NUMBER UNIT OP` (`50kW以上`) or
    `OP NUMBER UNIT` (`at least 50 kW`). A number followed by a unit that is not read as one predicate, or read as two, stops
    with `clarification_required` (`unparsed_literal`): a stated condition is never dropped or guessed."""
    q_norm = decision.normalize_text(text)
    if not unit_map:
        return {"status": "ok", "conditions": [], "verified_spans": []}

    norm_unit_map: dict[str, Any] = {}
    for k, v in unit_map.items():
        nk = decision.normalize_text(k)
        for key in (k, k.lower(), nk, nk.lower()):
            norm_unit_map[key] = v

    ops = tuple(op_map) if op_map is not None else DEFAULT_OP_MAP
    op_regex = "|".join(p for p, _ in ops)
    unit_regex = "|".join(re.escape(k) for k in sorted(norm_unit_map.keys(), key=len, reverse=True))
    hint_regex = "|".join(f"(?:{p})" for p, _ in var_hint_patterns) if var_hint_patterns else ""
    prefix = f"(?P<hint>{hint_regex})?\\s*(?:が|は|で|is|are)?\\s*" if hint_regex else "(?P<hint>)"
    unit_end = rf"(?P<unit>{unit_regex})(?![A-Za-z])"
    patterns = (
        re.compile(rf"{prefix}(?P<num>{_NUM})\s*{unit_end}\s*(?P<op>{op_regex})", flags=re.IGNORECASE),
        re.compile(rf"{prefix}(?P<op>{op_regex})\s*(?P<num>{_NUM})\s*{unit_end}", flags=re.IGNORECASE),
    )

    conditions: list[dict[str, Any]] = []
    verified_spans: list[dict[str, Any]] = []
    read_at: set[int] = set()

    def clarify(reason_code: str, message: str) -> dict[str, Any]:
        return {"status": "clarification_required", "reason_code": reason_code, "message": message,
                "conditions": [], "verified_spans": []}

    for m in sorted((m for pat in patterns for m in pat.finditer(q_norm)), key=lambda m: m.start("num")):
        hint = (m.group("hint") or "").strip()
        num_str = m.group("num")
        unit_raw = m.group("unit")
        op_raw = m.group("op")
        if m.start("num") in read_at:
            return clarify("unparsed_literal", f"{num_str}{unit_raw} reads as two conditions")

        spec = norm_unit_map.get(unit_raw) or norm_unit_map.get(unit_raw.lower())
        if spec is None:
            continue
        if isinstance(spec, dict):
            var_name = str(spec["variable"])
            quantity = str(spec["quantity"])
            canonical_unit = str(spec["unit"])
        else:
            var_name, quantity, canonical_unit = str(spec[0]), str(spec[1]), str(spec[2])

        if hint and var_hint_patterns:
            expected_qty = next((q for p, q in var_hint_patterns if re.fullmatch(p, hint, flags=re.IGNORECASE)), None)
            if expected_qty is not None and expected_qty != quantity:
                return {
                    "status": "rejected",
                    "reason_code": "unsupported_unit",
                    "message": f"dimension mismatch between {hint!r} ({expected_qty}) and unit {unit_raw!r} ({quantity})",
                    "conditions": [],
                    "verified_spans": [],
                }

        op_code = None
        for op_pat, code in ops:
            if re.fullmatch(op_pat, op_raw, flags=re.IGNORECASE):
                op_code = code
                break
        if op_code is None:
            continue

        read_at.add(m.start("num"))
        val = float(num_str.replace(",", ""))
        conditions.append(
            {
                "variable": var_name,
                "op": op_code,
                "value": val,
                "quantity": quantity,
                "unit": canonical_unit,
            }
        )
        verified_spans.append(
            {
                "matched_text": m.group(0).strip(),
                "number_literal": num_str,
                "literal_in_source": num_str in text,
                "variable": var_name,
                "op": op_code,
                "value": val,
                "unit": canonical_unit,
            }
        )

    for m in re.finditer(rf"(?P<num>{_LOOSE_NUM})\s*{unit_end}", q_norm, flags=re.IGNORECASE):
        if m.start("num") not in read_at:
            return clarify("unparsed_literal", f"{m.group(0).strip()!r} is not read as one condition; write it as NUMBER UNIT OP")

    if not conditions:
        for qpat in qualitative_patterns:
            if re.search(qpat, q_norm, flags=re.IGNORECASE):
                return clarify("clarify_threshold", "qualitative thresholds are not guessed; specify explicit numeric values and units")

    return {"status": "ok", "conditions": conditions, "verified_spans": verified_spans}


def _rounds_to(value: float, literal: str, allowed: Sequence[float], shift: int = 0) -> bool:
    """Whether `literal` is one of `allowed` written to its own number of decimals (42.0 as `42`, 12.3457 as `12.35`); with
    `shift`, `value` is the literal moved that many places (a percent: 0.9 as `90`)."""
    places = (len(literal.split(".", 1)[1]) if "." in literal else 0) + shift
    return any(abs(a - value) <= 0.5 * 10 ** -places * (1 + 1e-9) for a in allowed)


def verify_numeric_fidelity(
    text: str,
    allowed_numbers: Sequence[float | int],
    *,
    allowed_texts: Sequence[str] = (),
    units: Sequence[str] = (),
    ignore_patterns: Sequence[str] = (),
    forbidden_patterns: Sequence[str] = (),
) -> dict[str, Any]:
    """Check every number written in `text` (NFKC) against the authorized ones. A number passes when it is an authorized
    number rounded to the decimals it is written with; with `units`, a number written with one of them passes only when the
    same number with the same unit is written in `allowed_texts`. A date or a time passes only when `allowed_texts` holds
    it; a number word (`twelve`, `三十`) never passes, nor do digits not read as a number (`5,6`, `x7`). A number written
    with `%` also passes when its hundredth is authorized (`90%` for 0.9). Hashes and ids (hex holding a letter) and
    `ignore_patterns` (read without case, as `forbidden_patterns` are) are left out."""
    norm = decision.normalize_text(text)
    sources = [decision.normalize_text(t) for t in allowed_texts]
    unverified: list[str] = []
    for m in re.finditer(_DATE_TIME, norm):
        if not any(m.group(0) in t for t in sources):
            unverified.append(m.group(0))
    cleaned = re.sub(_DATE_TIME, " ", norm)
    cleaned = re.sub(_HEX_ID, " ", cleaned)
    for pat in ignore_patterns:
        cleaned = re.sub(pat, " ", cleaned, flags=re.IGNORECASE)
    unverified += [m.group(0) for m in re.finditer(_NUMBER_WORDS, cleaned, flags=re.IGNORECASE)]

    allowed = [float(x) for x in allowed_numbers]
    unit_regex = "|".join(re.escape(u) for u in sorted(units, key=len, reverse=True))
    with_unit = re.compile(rf"(?P<num>{_NUM})\s*(?P<unit>{unit_regex})(?![A-Za-z])") if units else None
    allowed_pairs: dict[str, list[float]] = {}
    if with_unit is not None:
        for t in sources:
            for m in with_unit.finditer(re.sub(_DATE_TIME, " ", t)):
                allowed_pairs.setdefault(m.group("unit"), []).append(float(m.group("num").replace(",", "")))

    checked = 0
    for m in re.finditer(_NUM, cleaned):
        checked += 1
        literal = m.group(0)
        value = float(literal.replace(",", ""))
        u = with_unit.match(cleaned, m.start()) if with_unit is not None else None
        ok = _rounds_to(value, literal, allowed_pairs.get(u.group("unit"), []) if u else allowed) or (
            u is None and re.match(r"\s*%", cleaned[m.end():]) is not None and _rounds_to(value / 100, literal, allowed, 2))
        if not ok:
            unverified.append(literal + (u.group("unit") if u else ""))
    unverified += re.findall(r"\d+", re.sub(_NUM, " ", cleaned))  # digits no number reading covers (`5,6`, `x7`)

    forbidden_matches: list[str] = []
    for fpat in forbidden_patterns:
        for m in re.finditer(fpat, text, flags=re.IGNORECASE):
            forbidden_matches.append(m.group(0))

    return {
        "passed": len(unverified) == 0 and len(forbidden_matches) == 0,
        "checked_numeric_tokens": checked,
        "unverified_tokens": unverified,
        "forbidden_matches": forbidden_matches,
    }


def _strings_of(obj: Any) -> list[str]:
    if isinstance(obj, str):
        return [obj]
    if isinstance(obj, list):
        return [s for item in obj for s in _strings_of(item)]
    if isinstance(obj, dict):
        return [s for v in obj.values() for s in _strings_of(v)]
    return []


def _extract_allowed_numbers_from_obj(obj: Any) -> list[float]:
    nums: list[float] = []
    if isinstance(obj, bool):
        return nums
    if isinstance(obj, (int, float)):
        nums.append(float(obj))
    elif isinstance(obj, list):
        for item in obj:
            nums.extend(_extract_allowed_numbers_from_obj(item))
    elif isinstance(obj, dict):
        for v in obj.values():
            nums.extend(_extract_allowed_numbers_from_obj(v))
    return nums


class SidecarPlugin:
    """Base interface for generic Tier-1 sidecar plugins."""

    sidecar_id = "generic-sidecar"

    def should_activate(
        self,
        prompt_entry: dict[str, Any],
        *,
        decision_router: decision.DecisionRouter | None = None,
    ) -> tuple[bool, dict[str, Any]]:
        raise NotImplementedError

    def decide_and_build(
        self,
        prompt_entry: dict[str, Any],
        *,
        decision_router: decision.DecisionRouter,
    ) -> dict[str, Any]:
        raise NotImplementedError

    def execute(self, request_payload: dict[str, Any], host_context: dict[str, Any]) -> dict[str, Any]:
        raise NotImplementedError

    def post_decide(
        self,
        prompt_entry: dict[str, Any],
        exec_result: dict[str, Any],
        *,
        decision_router: decision.DecisionRouter,
    ) -> dict[str, Any]:
        return {}

    def prepare_summary(
        self,
        prompt_entry: dict[str, Any],
        exec_result: dict[str, Any],
        post_decisions: dict[str, Any],
    ) -> dict[str, Any]:
        raise NotImplementedError


def prompt_text(prompt_entry: dict[str, Any]) -> str:
    """The user's text of a prompt: `text`, `prompt` or `data.text` (never the chat-templated ids)."""
    if isinstance(prompt_entry.get("text"), str):
        return prompt_entry["text"]
    if isinstance(prompt_entry.get("prompt"), str):
        return prompt_entry["prompt"]
    if isinstance(prompt_entry.get("data"), dict) and isinstance(prompt_entry["data"].get("text"), str):
        return prompt_entry["data"]["text"]
    return ""


class SubprocessSidecarAdapter(SidecarPlugin):
    """Generic config-driven sidecar adapter delegating Phase 2 execution to an external stdio process."""

    def __init__(
        self,
        config: dict[str, Any],
        *,
        base_dir: Path | None = None,
        model: Any = None,
        tok: Any = None,
        hidden_fn: Callable[[str, int], Any] | None = None,
    ) -> None:
        self.config = config
        self.base_dir = base_dir or Path(".")
        self.sidecar_id = str(config.get("sidecar_id") or "subprocess-sidecar")
        self.command = [str(x) for x in config.get("command", [])]
        if not self.command:
            raise ValueError("subprocess sidecar config requires non-empty 'command' list")
        self.protocol = str(config.get("protocol", "json_stdio"))
        if self.protocol not in ("json_stdio", "jsonrpc_stdio"):
            raise ValueError(f"unsupported sidecar protocol: {self.protocol!r}")
        self.rpc_method = str(config.get("rpc_method", "analyze"))
        self.timeout_sec = float(config.get("timeout_sec", 30.0))
        self.gate_cfg = dict(config.get("gate") or {})
        if self.gate_cfg.get("mode") not in ("always", "rules", "probe"):
            raise ValueError("sidecar config requires gate.mode: always, rules or probe")
        self.gate_probe = None
        if self.gate_cfg["mode"] == "probe":
            probe_path = Path(self.gate_cfg["probe_file"])
            if not probe_path.is_absolute():
                probe_path = self.base_dir / probe_path
            self.gate_probe = decision.ProbeBackend(
                probe_path, layer=self.gate_cfg.get("layer"), hidden_fn=hidden_fn, model=model, tok=tok
            )
        self.rubrics = list(config.get("rubrics") or [])
        self.unforwarded = {str(r["rubric_id"]) for r in self.rubrics if r.get("forward") is False}
        self.post_rubrics = list(config.get("post_rubrics") or [])
        self.literal_cfg = dict(config.get("literal_guard") or {})
        self.numeric_cfg = dict(config.get("numeric_guard") or {})
        self.host_state_file = config.get("host_state_file")
        self.skill_text, self.skill_sha256 = None, None
        if config.get("skill_file"):
            skill_path = Path(config["skill_file"])
            if not skill_path.is_absolute():
                skill_path = self.base_dir / skill_path
            raw = skill_path.read_bytes()
            self.skill_text, self.skill_sha256 = raw.decode("utf-8"), kv.sha256_bytes(raw)

    def load_host_context(self) -> dict[str, Any]:
        """Load host-separated state from host_state_file (never from prompt data)."""
        if not self.host_state_file:
            return {"host_state": None, "state_id": None, "state_sha256": None}
        p = Path(self.host_state_file)
        if not p.is_absolute():
            p = self.base_dir / p
        raw_bytes = p.read_bytes()
        state_obj = json.loads(raw_bytes.decode("utf-8"))
        state_sha = kv.sha256_bytes(raw_bytes)
        state_id = state_obj.get("state_id") if isinstance(state_obj, dict) else None
        return {"host_state": state_obj, "state_id": state_id or state_sha, "state_sha256": state_sha}

    def should_activate(
        self,
        prompt_entry: dict[str, Any],
        *,
        decision_router: decision.DecisionRouter | None = None,
    ) -> tuple[bool, dict[str, Any]]:
        mode = self.gate_cfg["mode"]
        text = prompt_text(prompt_entry)
        if mode == "always":
            return True, {"mode": "always"}
        if mode == "rules":
            if decision_router is None:
                raise ValueError("rules gate requires decision_router")
            spec = self.gate_cfg["rubric"]
            res = decision_router.decide({**spec, "input_text": text, "backend_policy": spec.get("backend_policy", "rules")})
            active_id = str(self.gate_cfg.get("activate_choice", "activate"))
            return res["choice"] == active_id, {"mode": "rules", "decision": res}
        if mode == "probe":
            # Optional deterministic pre-filter rules before probe
            if "pre_rubric" in self.gate_cfg and decision_router is not None:
                pre_req = decision.validate_request({**self.gate_cfg["pre_rubric"], "input_text": text})
                pre = decision_router.rules_backend.resolve(pre_req)
                if pre is not None and pre["choice"] in set(pre_req["abstention_ids"]):
                    return False, {"mode": "probe", "pre_filtered": pre}
            res = self.gate_probe.decide({**self.gate_cfg["rubric"], "input_text": text})
            active_id = str(self.gate_cfg.get("activate_choice", "activate"))
            return res["choice"] == active_id, {"mode": "probe", "decision": res}

    def decide_and_build(
        self,
        prompt_entry: dict[str, Any],
        *,
        decision_router: decision.DecisionRouter,
    ) -> dict[str, Any]:
        text = prompt_text(prompt_entry)
        resolved: dict[str, str] = {}
        traces: dict[str, Any] = {}

        for spec in self.rubrics:
            when = spec.get("when")
            if isinstance(when, dict) and any(resolved.get(k) != v for k, v in when.items()):
                continue
            rid = str(spec["rubric_id"])
            res = decision_router.decide(
                {
                    **spec,
                    "input_text": text,
                    "context": {"resolved": dict(resolved), "data": prompt_entry.get("data")},
                    "skill": self.skill_text,
                }
            )
            traces[rid] = res
            choice = res["choice"]
            resolved[rid] = choice
            abs_ids = set(spec.get("abstention_ids", []))
            if choice in abs_ids:
                status = "clarification_required" if choice == "clarify" else "rejected_unsupported"
                return {
                    "status": status,
                    "decisions": resolved,
                    "decision_traces": traces,
                    "conditions": [],
                    "questions": None,
                    "message": f"abstained at slot {rid!r}: {choice}",
                }

        conditions: list[dict[str, Any]] = []
        if self.literal_cfg:
            lit = extract_literal_conditions(
                text,
                unit_map=self.literal_cfg.get("unit_map", {}),
                op_map=self.literal_cfg.get("op_map"),
                qualitative_patterns=self.literal_cfg.get("qualitative_patterns", ()),
                var_hint_patterns=self.literal_cfg.get("var_hint_patterns", ()),
            )
            traces["literal_guard"] = lit
            if lit["status"] != "ok":
                status = "clarification_required" if lit["status"] == "clarification_required" else "rejected_unsupported"
                return {
                    "status": status,
                    "decisions": resolved,
                    "decision_traces": traces,
                    "conditions": [],
                    "questions": None,
                    "message": lit.get("message", "literal guard abstained"),
                }
            conditions = lit["conditions"]

        sent = {k: v for k, v in resolved.items() if k not in self.unforwarded}
        questions = {"decisions": sent, "conditions": conditions, "input_text": text}
        return {
            "status": "ok",
            "decisions": sent,
            "decision_traces": traces,
            "conditions": conditions,
            "questions": questions,
        }

    def execute(self, request_payload: dict[str, Any], host_context: dict[str, Any]) -> dict[str, Any]:
        payload = {
            "schema": EXEC_REQUEST_SCHEMA,
            "questions": request_payload.get("questions"),
            "decisions": request_payload.get("decisions"),
            "conditions": request_payload.get("conditions", []),
            "host_state": host_context.get("host_state"),
        }
        stdin_obj = (
            {"jsonrpc": "2.0", "id": 1, "method": self.rpc_method, "params": payload}
            if self.protocol == "jsonrpc_stdio"
            else payload
        )
        try:
            proc = subprocess.run(
                self.command,
                input=json.dumps(stdin_obj, ensure_ascii=False) + "\n",
                text=True,
                capture_output=True,
                timeout=self.timeout_sec,
                check=False,
            )
        except Exception as exc:
            return {"status": "error", "error": f"{type(exc).__name__}: {exc}"}

        if proc.returncode != 0:
            return {
                "status": "error",
                "error": f"sidecar process exited with code {proc.returncode}: {proc.stderr.strip()}",
            }
        raw_out = proc.stdout.strip()
        if not raw_out:
            return {"status": "error", "error": "sidecar process returned empty stdout"}
        try:
            parsed = json.loads(raw_out.splitlines()[-1])
        except json.JSONDecodeError as exc:
            return {"status": "error", "error": f"invalid JSON from sidecar process: {exc}"}

        if self.protocol == "jsonrpc_stdio":
            if parsed.get("error") is not None:
                return {"status": "error", "error": parsed["error"]}
            parsed = parsed.get("result")
        if not isinstance(parsed, dict):
            return {"status": "error", "error": "sidecar response must be a JSON object"}
        return parsed

    def post_decide(
        self,
        prompt_entry: dict[str, Any],
        exec_result: dict[str, Any],
        *,
        decision_router: decision.DecisionRouter,
    ) -> dict[str, Any]:
        if not self.post_rubrics or exec_result.get("status") == "error":
            return {}
        out: dict[str, Any] = {}
        for spec in self.post_rubrics:
            rid = str(spec["rubric_id"])
            field = spec.get("input_field")
            if isinstance(field, str) and isinstance(exec_result.get(field), str):
                text = exec_result[field]
            else:
                text = decision.canonical_json(exec_result)
            out[rid] = decision_router.decide({**spec, "input_text": text, "context": {"exec_result": exec_result}})
        return out

    def prepare_summary(
        self,
        prompt_entry: dict[str, Any],
        exec_result: dict[str, Any],
        post_decisions: dict[str, Any],
    ) -> dict[str, Any]:
        if exec_result.get("status") == "error":  # the error itself stays in sidecar_result, not in the text
            msg = "The external engine failed; no result is given."
            return {
                "headline": "Sidecar error",
                "facts": [],
                "limitations": ["No numbers were generated after sidecar error."],
                "allowed_numbers": [],
                "fallback_text": msg,
                "summarize": False,
                "state_id": None,
                "sources": {},
            }
        allowed = exec_result.get("allowed_numbers")
        if not isinstance(allowed, list):
            allowed = _extract_allowed_numbers_from_obj(exec_result.get("answers", exec_result))
        facts = exec_result.get("facts")
        if not isinstance(facts, list):
            facts = [decision.canonical_json(exec_result.get("answers", exec_result))]
        limitations = exec_result.get("limitations")
        if not isinstance(limitations, list):
            limitations = []
        fallback_text = exec_result.get("fallback_text")
        if not isinstance(fallback_text, str):
            fallback_text = "\n".join(str(x) for x in facts)
        return {
            "headline": str(exec_result.get("headline", "Verified sidecar result")),
            "facts": [str(x) for x in facts],
            "limitations": [str(x) for x in limitations],
            "allowed_numbers": [float(x) for x in allowed if not isinstance(x, bool)],
            "fallback_text": fallback_text,
            "summarize": bool(exec_result.get("summarize", True)),
            "state_id": exec_result.get("state_id"),
            "sources": exec_result.get("sources") if isinstance(exec_result.get("sources"), dict) else {},
        }


class PythonPluginAdapter(SidecarPlugin):
    """Load an external SidecarPlugin class or factory via `module.path:Symbol`."""

    @staticmethod
    def load(spec: str, config: dict[str, Any], *, base_dir: Path | None = None) -> SidecarPlugin:
        mod_name, sep, attr_name = spec.partition(":")
        if not sep or not mod_name or not attr_name:
            raise ValueError(f"plugin spec must be 'module.path:Symbol', got {spec!r}")
        mod = importlib.import_module(mod_name)
        sym = getattr(mod, attr_name)
        instance = sym(config, base_dir=base_dir) if callable(sym) else sym
        for req_method in ("should_activate", "decide_and_build", "execute", "post_decide", "prepare_summary"):
            if not hasattr(instance, req_method):
                raise ValueError(f"plugin {spec!r} missing required method {req_method!r}")
        return instance


class SidecarRunner:
    """Orchestrates Phase 0..4 for a configured SidecarPlugin and DecisionRouter."""

    def __init__(
        self,
        plugin: SidecarPlugin,
        decision_router: decision.DecisionRouter,
        *,
        numeric_guard_cfg: dict[str, Any] | None = None,
        host_context_loader: Callable[[], dict[str, Any]] | None = None,
    ) -> None:
        self.plugin = plugin
        self.decision_router = decision_router
        self.skill_text = getattr(plugin, "skill_text", None)
        self.skill_sha256 = getattr(plugin, "skill_sha256", None)
        self.numeric_guard_cfg = dict(numeric_guard_cfg or {})
        self.host_context_loader = host_context_loader

    @classmethod
    def from_config(
        cls,
        config_or_path: str | Path | dict[str, Any],
        *,
        model: Any = None,
        tok: Any = None,
        model_dir: str | Path | None = None,
        logit_fn: Callable[[str, str, Sequence[str]], Sequence[float]] | None = None,
        hidden_fn: Callable[[str, int], Any] | None = None,
    ) -> SidecarRunner:
        base_dir: Path | None = None
        if isinstance(config_or_path, (str, Path)):
            p = Path(config_or_path)
            base_dir = p.parent
            cfg = json.loads(p.read_text(encoding="utf-8"))
        else:
            cfg = dict(config_or_path)
        if cfg.get("schema", CONFIG_SCHEMA) != CONFIG_SCHEMA:
            raise ValueError(f"unsupported sidecar config schema: {cfg.get('schema')!r}")

        dec_cfg = dict(cfg.get("decision") or {})
        readout = None
        if model is not None or logit_fn is not None or dec_cfg.get("model"):
            readout = decision.Readout1TokBackend(
                model_dir=model_dir or dec_cfg.get("model"),
                model=model,
                tok=tok,
                logit_fn=logit_fn,
            )
        student = None
        if dec_cfg.get("student_dir"):
            sp = Path(dec_cfg["student_dir"])
            if not sp.is_absolute() and base_dir is not None:
                sp = base_dir / sp
            student = decision.EncoderStudentBackend(sp)
        probe = None
        if dec_cfg.get("probe_file"):
            pp = Path(dec_cfg["probe_file"])
            if not pp.is_absolute() and base_dir is not None:
                pp = base_dir / pp
            probe = decision.ProbeBackend(
                pp, layer=dec_cfg.get("probe_layer"), hidden_fn=hidden_fn, model_dir=model_dir, model=model, tok=tok
            )
        router = decision.DecisionRouter(probe_backend=probe, readout_backend=readout, student_backend=student)

        if "plugin" in cfg:
            plugin = PythonPluginAdapter.load(str(cfg["plugin"]), cfg, base_dir=base_dir)
            loader = getattr(plugin, "load_host_context", None)
        else:
            plugin = SubprocessSidecarAdapter(cfg, base_dir=base_dir, model=model, tok=tok, hidden_fn=hidden_fn)
            loader = plugin.load_host_context
        return cls(plugin, router, numeric_guard_cfg=cfg.get("numeric_guard"), host_context_loader=loader)

    def should_activate(self, prompt_entry: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
        return self.plugin.should_activate(prompt_entry, decision_router=self.decision_router)

    def run(
        self,
        prompt_entry: dict[str, Any],
        *,
        generate_summary_fn: Callable[[str, list[str], list[str]], str] | None = None,
        host_context: dict[str, Any] | None = None,
        prechecked_gate: tuple[bool, dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Run Phase 0..4 deterministically without leaking prompt data into host_state."""
        if prechecked_gate is not None:
            active, gate_trace = prechecked_gate
        else:
            active, gate_trace = self.should_activate(prompt_entry)
        if not active:
            return {"activated": False, "events": [], "text": None, "sidecar": None, "gate_trace": gate_trace}

        phase1 = self.plugin.decide_and_build(prompt_entry, decision_router=self.decision_router)
        traces: dict[str, Any] = {"gate": gate_trace, "pre": phase1.get("decision_traces", {})}
        if phase1.get("status") != "ok":
            msg = str(phase1.get("message", "sidecar abstained before execution"))
            sidecar_obj = {
                "schema": RESULT_SCHEMA,
                "sidecar_id": self.plugin.sidecar_id,
                "phase_reached": 1,
                "status": phase1["status"],
                "decision_traces": traces,
                "state_id": None,
                "state_sha256": None,
                "sources": {},
                "numeric_guard_passed": None,
                "numeric_guard": None,
                "fallback_used": True,
                "sidecar_result": None,
                "skill_sha256": self.skill_sha256,
            }
            return {"activated": True, "events": [0], "text": msg, "sidecar": sidecar_obj}

        # Host-Separation: ignore any prompt-supplied host_state; only read from host loader / host arg.
        resolved_host = host_context if host_context is not None else (
            self.host_context_loader() if self.host_context_loader is not None
            else {"host_state": None, "state_id": None, "state_sha256": None}
        )
        exec_res = self.plugin.execute(phase1, resolved_host)
        post_dec = self.plugin.post_decide(prompt_entry, exec_res, decision_router=self.decision_router)
        if post_dec:
            traces["post"] = post_dec

        prep = self.plugin.prepare_summary(prompt_entry, exec_res, post_dec)
        fallback_text = prep["fallback_text"]
        final_text = fallback_text
        fallback_used = True
        allowed_texts = [*prep["facts"], *_strings_of(exec_res)]

        def guard(text: str) -> dict[str, Any]:
            return verify_numeric_fidelity(
                text,
                prep["allowed_numbers"],
                allowed_texts=allowed_texts,
                units=self.numeric_guard_cfg.get("units", ()),
                ignore_patterns=self.numeric_guard_cfg.get("ignore_patterns", ()),
                forbidden_patterns=self.numeric_guard_cfg.get("forbidden_patterns", ()),
            )

        guard_res = guard(fallback_text)

        if generate_summary_fn is not None and prep.get("summarize", True) and exec_res.get("status") != "error":
            candidate = str(generate_summary_fn(prep["headline"], prep["facts"], prep["limitations"])).strip()
            cand_guard = guard(candidate)
            guard_res = cand_guard
            if candidate and cand_guard["passed"]:
                final_text = candidate
                fallback_used = False
            else:
                final_text = fallback_text
                fallback_used = True

        sidecar_obj = {
            "schema": RESULT_SCHEMA,
            "sidecar_id": self.plugin.sidecar_id,
            "phase_reached": 4 if exec_res.get("status") != "error" else 2,
            "status": "error" if exec_res.get("status") == "error" else "ok",
            "decision_traces": traces,
            "state_id": resolved_host.get("state_id") or prep.get("state_id"),  # the host's own, never the engine's over it
            "state_sha256": resolved_host.get("state_sha256"),
            "sources": prep.get("sources", {}),
            "numeric_guard_passed": bool(guard_res["passed"]),
            "numeric_guard": guard_res,
            "fallback_used": fallback_used,
            "sidecar_result": exec_res,
            "skill_sha256": self.skill_sha256,
        }
        return {"activated": True, "events": [0], "text": final_text, "sidecar": sidecar_obj}
