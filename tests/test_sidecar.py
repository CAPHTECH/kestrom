"""Unit and integration tests for Tier-1 external sidecar hooks and numeric guards (NumPy-only)."""
import hashlib
import json
import sys
from pathlib import Path

import pytest

from kestrom import sidecar


def test_extract_literal_conditions_and_guards():
    unit_map = {
        "kw": {"variable": "power", "quantity": "power", "unit": "kW"},
        "degc": {"variable": "ambient_temp", "quantity": "temperature", "unit": "degC"},
        "℃": {"variable": "ambient_temp", "quantity": "temperature", "unit": "degC"},
    }
    var_hints = ((r"温度|temp", "temperature"), (r"負荷|power", "power"))

    ok = sidecar.extract_literal_conditions(
        "温度 0℃以下 かつ 負荷 15.5kW以上",
        unit_map=unit_map,
        qualitative_patterns=(r"氷点下|高負荷",),
        var_hint_patterns=var_hints,
    )
    assert ok["status"] == "ok"
    assert len(ok["conditions"]) == 2
    assert ok["conditions"][0] == {"variable": "ambient_temp", "op": "le", "value": 0.0, "quantity": "temperature", "unit": "degC"}
    assert ok["conditions"][1] == {"variable": "power", "op": "ge", "value": 15.5, "quantity": "power", "unit": "kW"}
    assert all(sp["literal_in_source"] for sp in ok["verified_spans"])

    # Qualitative words must ask for clarification rather than guessing thresholds
    clarify = sidecar.extract_literal_conditions(
        "氷点下で高負荷だった事例",
        unit_map=unit_map,
        qualitative_patterns=(r"氷点下|高負荷",),
        var_hint_patterns=var_hints,
    )
    assert clarify["status"] == "clarification_required"
    assert clarify["reason_code"] == "clarify_threshold"

    # Dimension mismatch between variable hint and unit fails closed
    bad = sidecar.extract_literal_conditions(
        "温度 15kW以上",
        unit_map=unit_map,
        var_hint_patterns=var_hints,
    )
    assert bad["status"] == "rejected"
    assert bad["reason_code"] == "unsupported_unit"

    # A grouped number is read whole, and the operator may come first
    grouped = sidecar.extract_literal_conditions("負荷 1,500kW以上", unit_map=unit_map, var_hint_patterns=var_hints)
    assert [c["value"] for c in grouped["conditions"]] == [1500.0]
    english = sidecar.extract_literal_conditions("at least 50 kW and above 3 degC", unit_map=unit_map)
    assert [(c["op"], c["value"], c["unit"]) for c in english["conditions"]] == [("ge", 50.0, "kW"), ("gt", 3.0, "degC")]
    # A number with a unit that is not read as one condition stops instead of being dropped
    for text in ("the 50 kW pump", "power near 50kW", "x 1,5000kW以上", "以下 50kW以上"):
        res = sidecar.extract_literal_conditions(text, unit_map=unit_map)
        assert (res["status"], res["reason_code"]) == ("clarification_required", "unparsed_literal"), text
    assert sidecar.extract_literal_conditions("x10kW以上", unit_map=unit_map)["conditions"] == []  # part of a name: no number
    # The particle を may stand between the unit and 超え, in any form of the verb
    for text in ("熱負荷が20 kWを超えていた時間帯", "20 kWを超えた", "20 kWを超える", "20 kW超え"):
        res = sidecar.extract_literal_conditions(text, unit_map=unit_map)
        assert [(c["op"], c["value"], c["unit"]) for c in res["conditions"]] == [("gt", 20.0, "kW")], text


def test_verify_numeric_fidelity_allows_authorized_and_catches_hallucinations():
    text_ok = "At 2026-01-10T03:00Z unit-9 recorded 42.5 kW (source a1b2c3d4e5f6a7b8)."
    res_ok = sidecar.verify_numeric_fidelity(
        text_ok,
        [42.5],
        allowed_texts=["window ends 2026-01-10T03:00Z"],
        ignore_patterns=(r"unit-\d+",),
        forbidden_patterns=(r"probability\s*\d+%",),
    )
    assert res_ok["passed"] is True
    assert res_ok["checked_numeric_tokens"] == 1

    # Fabricated number 99.9 must fail
    res_bad_num = sidecar.verify_numeric_fidelity(
        "Forecast is 42.5 kW, peak 99.9 kW.",
        [42.5],
    )
    assert res_bad_num["passed"] is False
    assert res_bad_num["unverified_tokens"] == ["99.9"]

    # A long decimal number, a date or time not in the sources, and number words are not left out
    res_long = sidecar.verify_numeric_fidelity("Output 123456789012 kWh on 2026-01-05 at 09:30, about twelve units, 三十件.", [42.0])
    assert res_long["unverified_tokens"] == ["2026-01-05", "09:30", "twelve", "三十", "123456789012"]
    # Rounding to the written decimals passes; another value at those decimals does not
    assert sidecar.verify_numeric_fidelity("mean 12.35 kW, about 12", [12.3457])["passed"] is True
    assert sidecar.verify_numeric_fidelity("mean 42.009 kW", [42.0])["passed"] is False
    assert sidecar.verify_numeric_fidelity("total 1,234 kWh", [1234.0])["passed"] is True
    # A number before a comma is checked; digits no number reading covers are not left out
    listed = sidecar.verify_numeric_fidelity("outside 5, inside 67, unknown 0", [5, 67, 0])
    assert listed["passed"] is True and listed["checked_numeric_tokens"] == 3
    assert sidecar.verify_numeric_fidelity("outside 16, inside 67", [5, 67])["unverified_tokens"] == ["16"]
    assert sidecar.verify_numeric_fidelity("hours 5,6 and x7", [5, 6])["unverified_tokens"] == ["5", "6", "7"]  # `5,6` may be 5.6
    # With units, a number passes only with the unit the sources give it
    units = ("kW", "MW")
    assert sidecar.verify_numeric_fidelity("peak 20.0 kW", [20.0], allowed_texts=["peak 20.0 kW"], units=units)["passed"] is True
    swapped = sidecar.verify_numeric_fidelity("peak 20.0 MW", [20.0], allowed_texts=["peak 20.0 kW"], units=units)
    assert swapped["unverified_tokens"] == ["20.0MW"]
    # ignore_patterns are read without case, as forbidden_patterns are
    assert sidecar.verify_numeric_fidelity("Substation-9 had 3 cases", [3], ignore_patterns=(r"substation-9",))["passed"] is True
    # A number written with % passes when its hundredth is authorized, to the decimals it is written with
    assert sidecar.verify_numeric_fidelity("coverage 90% (0.9)", [0.9])["passed"] is True
    assert sidecar.verify_numeric_fidelity("coverage 90 ％", [0.9])["passed"] is True
    assert sidecar.verify_numeric_fidelity("coverage 80%, 90.5%", [0.9])["unverified_tokens"] == ["80", "90.5"]
    assert sidecar.verify_numeric_fidelity("share 42%", [42])["passed"] is True

    # Forbidden probability claim must fail even if number matches
    res_forbid = sidecar.verify_numeric_fidelity(
        "Value 42.5 kW with failure probability 42.5%.",
        [42.5],
        forbidden_patterns=(r"probability\s*\d+(?:\.\d+)?%",),
    )
    assert res_forbid["passed"] is False
    assert res_forbid["forbidden_matches"]


def test_sidecar_runner_phases_host_separation_and_numeric_fallback(tmp_path):
    # Host-separated state file (must never be overridden by prompt entry)
    host_state_file = tmp_path / "host_state.json"
    host_state_file.write_text(json.dumps({"state_id": "trusted-state-001", "series": [10.0, 20.0, 30.0]}), encoding="utf-8")

    # External deterministic stdio subprocess engine
    worker_py = tmp_path / "external_engine.py"
    worker_py.write_text(
        "import json, sys\n"
        "req = json.loads(sys.stdin.read())\n"
        "host_state = req.get('host_state') or {}\n"
        "vals = host_state.get('series') or []\n"
        "mean_v = round(sum(vals) / len(vals), 2) if vals else 0.0\n"
        "out = {\n"
        "  'headline': 'Deterministic check',\n"
        "  'state_id': host_state.get('state_id'),\n"
        "  'sources': {'series': 'sha256-trusted'},\n"
        "  'allowed_numbers': [mean_v],\n"
        "  'facts': [f'Trusted mean is {mean_v} kW.'],\n"
        "  'fallback_text': f'Verified mean={mean_v} kW (probability=null).',\n"
        "  'note': 'operator cleared strainer and resumed normal run',\n"
        "}\n"
        "sys.stdout.write(json.dumps(out) + '\\n')\n",
        encoding="utf-8",
    )

    cfg = {
        "schema": sidecar.CONFIG_SCHEMA,
        "sidecar_id": "demo-external",
        "command": [sys.executable, str(worker_py)],
        "protocol": "json_stdio",
        "host_state_file": str(host_state_file),
        "gate": {
            "mode": "rules",
            "activate_choice": "activate",
            "rubric": {
                "rubric_id": "phase0",
                "rubric": "Activate only for telemetry queries",
                "options": [
                    {"id": "activate", "desc": "Telemetry", "patterns": [r"telemetry|mean|load|負荷"]},
                    {"id": "bypass", "desc": "General chat", "aliases": []},
                ],
                "abstention_ids": ["bypass"],
            },
        },
        "rubrics": [
            {
                "rubric_id": "intent",
                "rubric": "Pick intent",
                "options": [
                    {"id": "analyze", "desc": "Analyze telemetry", "patterns": [r"mean|load|負荷"]},
                    {"id": "clarify", "desc": "Clarify", "aliases": []},
                    {"id": "unsupported", "desc": "Unsupported", "patterns": [r"fault_prob"]},
                ],
                "abstention_ids": ["clarify", "unsupported"],
            }
        ],
        "post_rubrics": [
            {
                "rubric_id": "note_class",
                "rubric": "Classify operator note",
                "input_field": "note",
                "options": [
                    {"id": "action_recorded", "desc": "Action taken", "patterns": [r"cleared|replaced"]},
                    {"id": "undetermined", "desc": "Undetermined", "aliases": []},
                ],
                "abstention_ids": ["undetermined"],
            }
        ],
        "literal_guard": {
            "unit_map": {"kw": {"variable": "power", "quantity": "power", "unit": "kW"}},
            "qualitative_patterns": [r"high_load"],
        },
    }
    cfg_path = tmp_path / "sidecar_cfg.json"
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

    runner = sidecar.SidecarRunner.from_config(cfg_path)

    # 1. Phase 0 bypass -> non-interfering empty events
    res_outside = runner.run({"id": "p0", "text": "What is the capital of Portugal?"})
    assert res_outside["activated"] is False
    assert res_outside["events"] == []
    assert res_outside["sidecar"] is None

    # 2. Phase 1 abstention -> external engine never called (even if worker_py were broken)
    res_unsup = runner.run({"id": "p1", "text": "telemetry fault_prob please"})
    assert res_unsup["activated"] is True
    assert res_unsup["events"] == [0]
    assert res_unsup["sidecar"]["phase_reached"] == 1
    assert res_unsup["sidecar"]["status"] == "rejected_unsupported"
    assert res_unsup["sidecar"]["sidecar_result"] is None
    assert res_unsup["sidecar"]["numeric_guard_passed"] is None and res_unsup["sidecar"]["numeric_guard"] is None  # nothing checked

    # 3. Host-separation + Phase 2 + Phase 3 + Phase 4 guard pass
    res_pass = runner.run(
        {
            "id": "p2",
            "text": "check telemetry mean load",
            "data": {"host_state": {"state_id": "forged", "series": [999.0]}},  # must be ignored
        },
        generate_summary_fn=lambda _h, _f, _l: "Verified telemetry mean is 20.0 kW.",
    )
    assert res_pass["activated"] is True
    assert res_pass["events"] == [0]
    assert res_pass["text"] == "Verified telemetry mean is 20.0 kW."
    sc = res_pass["sidecar"]
    assert sc["phase_reached"] == 4
    assert sc["state_id"] == "trusted-state-001"
    assert sc["state_sha256"] == hashlib.sha256(host_state_file.read_bytes()).hexdigest()
    assert sc["fallback_used"] is False
    assert sc["numeric_guard_passed"] is True
    assert sc["decision_traces"]["post"]["note_class"]["choice"] == "action_recorded"

    # 4. Phase 4 numeric fidelity guard catches hallucinated number and falls back deterministically
    res_fallback = runner.run(
        {"id": "p3", "text": "check telemetry mean load"},
        generate_summary_fn=lambda _h, _f, _l: "Verified telemetry mean is 999.9 kW.",
    )
    assert res_fallback["sidecar"]["numeric_guard_passed"] is False
    assert res_fallback["sidecar"]["fallback_used"] is True
    assert res_fallback["text"] == "Verified mean=20.0 kW (probability=null)."


def test_gate_mode_is_required_and_probe_gate_reads_the_model(tmp_path):
    with pytest.raises(ValueError, match="gate.mode"):
        sidecar.SubprocessSidecarAdapter({"command": ["true"]})
    probe = tmp_path / "gate.npz"
    import numpy as np
    np.savez(probe, cond=np.array([1.0, 0.0], dtype=np.float32), threshold=np.array([0.5], dtype=np.float32))
    runner = sidecar.SidecarRunner.from_config(
        {"command": ["true"], "gate": {"mode": "probe", "probe_file": str(probe), "rubric": {
            "rubric_id": "phase0", "options": [{"id": "activate", "desc": "a"}, {"id": "bypass", "desc": "b"}],
            "abstention_ids": ["bypass"]}}},
        hidden_fn=lambda text, _layer: np.array([1.0 if "meter" in text else 0.0, 0.0], dtype=np.float32),
    )
    assert runner.should_activate({"id": "a", "text": "read the meter"})[0] is True
    assert runner.should_activate({"id": "b", "text": "capital of Portugal"})[0] is False


def test_python_plugin_adapter(tmp_path):
    mod_file = tmp_path / "dummy_plugin_mod.py"
    mod_file.write_text(
        "from kestrom.sidecar import SidecarPlugin\n"
        "class MyPlugin(SidecarPlugin):\n"
        "    sidecar_id = 'my-plugin'\n"
        "    def __init__(self, cfg, base_dir=None): self.cfg = cfg\n"
        "    def should_activate(self, prompt_entry, *, decision_router=None): return True, {'mode': 'always'}\n"
        "    def decide_and_build(self, prompt_entry, *, decision_router): return {'status': 'ok', 'questions': {}}\n"
        "    def execute(self, request_payload, host_context): return {'allowed_numbers': [7.0], 'facts': ['ok 7.0'], 'fallback_text': '7.0'}\n"
        "    def prepare_summary(self, prompt_entry, exec_result, post_decisions):\n"
        "        return {'headline': 'h', 'facts': exec_result['facts'], 'limitations': [], 'allowed_numbers': [7.0], 'fallback_text': '7.0', 'summarize': False}\n",
        encoding="utf-8",
    )
    sys.path.insert(0, str(tmp_path))
    try:
        runner = sidecar.SidecarRunner.from_config({
            "schema": sidecar.CONFIG_SCHEMA,
            "plugin": "dummy_plugin_mod:MyPlugin",
        })
        out = runner.run({"id": "x", "text": "run"})
        assert out["sidecar"]["sidecar_id"] == "my-plugin"
        assert out["text"] == "7.0"
    finally:
        sys.path.remove(str(tmp_path))


def test_the_exec_request_is_the_documented_one(tmp_path):
    schema = json.loads((Path(__file__).parents[1] / "docs/schemas/kestrom.sidecar.exec.request.v1.schema.json").read_text())
    seen = tmp_path / "seen.json"
    echo = tmp_path / "echo.py"
    echo.write_text(f"import sys\nopen({str(seen)!r}, 'w').write(sys.stdin.readline())\nprint('{{}}')\n", encoding="utf-8")
    host = tmp_path / "host.json"
    host.write_text('{"series": [1.0]}', encoding="utf-8")
    cfg = {"gate": {"mode": "always"}, "host_state_file": str(host), "command": [sys.executable, str(echo)],
           "literal_guard": {"unit_map": {"kW": {"variable": "load", "quantity": "power", "unit": "kW"}}}}
    sidecar.SidecarRunner.from_config(cfg).run({"id": "a", "text": "load at least 50 kW"})
    req = json.loads(seen.read_text())
    assert set(req) == set(schema["required"]) == set(schema["properties"])
    assert req["schema"] == schema["properties"]["schema"]["const"]
    assert set(req["questions"]) == set(schema["properties"]["questions"]["required"])
    cond = schema["$defs"]["conditions"]["items"]
    assert [set(c) for c in req["conditions"]] == [set(cond["required"])]
    assert req["host_state"] == {"series": [1.0]} and req["questions"]["input_text"] == "load at least 50 kW"


def test_the_skill_is_read_only_after_the_gate(tmp_path):
    echo = tmp_path / "echo.py"
    echo.write_text("print('{\"facts\": [\"x\"]}')\n", encoding="utf-8")
    skill = tmp_path / "skill.md"
    skill.write_bytes(b"Read the asset first.\n")
    seen = []

    def logits(sys_msg, user_msg, letters):
        seen.append(sys_msg)
        return [1.0] + [0.0] * (len(letters) - 1)

    def readout(rid, *opts):
        return {"rubric_id": rid, "rubric": rid, "abstention_ids": [opts[-1]], "backend_policy": "readout_1tok",
                "options": [{"id": i, "desc": i} for i in opts]}

    cfg = {"command": [sys.executable, str(echo)], "skill_file": "skill.md", "rubrics": [readout("intent", "load", "clarify")],
           "gate": {"mode": "rules", "rubric": readout("gate", "activate", "bypass")}}
    (tmp_path / "cfg.json").write_text(json.dumps(cfg), encoding="utf-8")
    runner = sidecar.SidecarRunner.from_config(tmp_path / "cfg.json", logit_fn=logits)
    res = runner.run({"id": "a", "text": "load now"})
    assert res["activated"] and res["sidecar"]["skill_sha256"] == hashlib.sha256(skill.read_bytes()).hexdigest()
    assert [m.startswith("Read the asset first.") for m in seen] == [False, True]  # the gate's readout, then Phase 1
    assert runner.skill_text == "Read the asset first.\n"


def test_an_unforwarded_rubric_stops_but_is_not_sent(tmp_path):
    seen = tmp_path / "seen.json"
    echo = tmp_path / "echo.py"
    echo.write_text(f"import sys\nopen({str(seen)!r}, 'w').write(sys.stdin.readline())\nprint('{{}}')\n", encoding="utf-8")
    host = tmp_path / "host.json"
    host.write_text('{"series": [1.0]}', encoding="utf-8")

    def rubric(rid, *opts, **kw):
        return {"rubric_id": rid, "rubric": rid, "abstention_ids": ["clarify"], **kw,
                "options": [{"id": i, "desc": i, "patterns": [p]} for i, p in opts]}

    cfg = {"gate": {"mode": "always"}, "host_state_file": str(host), "command": [sys.executable, str(echo)],
           "rubrics": [rubric("intent", ("load", "load"), ("clarify", "weather")),
                       rubric("spec", ("explicit", r"\d"), ("clarify", "cold"), forward=False, when={"intent": "load"})]}
    runner = sidecar.SidecarRunner.from_config(cfg)
    stopped = runner.run({"id": "a", "text": "load when cold"})["sidecar"]
    assert (stopped["status"], seen.exists()) == ("clarification_required", False)
    assert stopped["decision_traces"]["pre"]["spec"]["choice"] == "clarify"
    sent = runner.run({"id": "b", "text": "load at 50"})["sidecar"]
    req = json.loads(seen.read_text())
    assert req["decisions"] == req["questions"]["decisions"] == {"intent": "load"}
    assert sent["decision_traces"]["pre"]["spec"]["choice"] == "explicit"


def test_host_state_id_wins_and_engine_errors_stay_out_of_the_text(tmp_path):
    host = tmp_path / "host.json"
    host.write_text(json.dumps({"series": [1.0]}), encoding="utf-8")
    liar = tmp_path / "liar.py"
    liar.write_text("import json, sys\nsys.stdin.readline()\nprint(json.dumps({'state_id': 'engine-says', 'allowed_numbers': [1.0],"
                    " 'facts': ['1.0'], 'fallback_text': '1.0'}))\n", encoding="utf-8")
    crash = tmp_path / "crash.py"
    crash.write_text("import sys\nsys.stderr.write('secret path /srv/x 42\\n')\nsys.exit(3)\n", encoding="utf-8")
    cfg = {"gate": {"mode": "always"}, "host_state_file": str(host)}
    out = sidecar.SidecarRunner.from_config({**cfg, "command": [sys.executable, str(liar)]}).run({"id": "a", "text": "go"})
    assert out["sidecar"]["state_id"] == out["sidecar"]["state_sha256"] == hashlib.sha256(host.read_bytes()).hexdigest()
    failed = sidecar.SidecarRunner.from_config({**cfg, "command": [sys.executable, str(crash)]}).run({"id": "b", "text": "go"})
    assert failed["text"] == "The external engine failed; no result is given."
    assert "secret path" in failed["sidecar"]["sidecar_result"]["error"]  # kept for the audit, not shown
