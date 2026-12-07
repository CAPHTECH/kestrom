"""Unit tests for closed-choice Decision Readout & multi-backend routing (NumPy-only)."""
import hashlib
import json
import sys

import numpy as np
import pytest

import kestrom.__main__ as k
from kestrom import decision


def _base_options(n=4):
    opts = [{"id": f"opt_{i}", "desc": f"Option {i} description", "aliases": [f"alias{i}"]} for i in range(n)]
    opts.append({"id": "clarify", "desc": "Missing required slot", "aliases": []})
    opts.append({"id": "unsupported", "desc": "Out of scope", "aliases": [], "patterns": [r"forbidden_prob|control_write"]})
    return opts


def test_validate_request_and_rubric_hash_determinism():
    opts = _base_options(3)
    req = {
        "rubric_id": "intent",
        "rubric": "Classify user intent.",
        "options": opts,
        "abstention_ids": ["clarify", "unsupported"],
        "input_text": "check forecast",
    }
    v = decision.validate_request(req)
    assert v["schema"] == decision.REQUEST_SCHEMA
    h1 = decision.rubric_hash(v["rubric_id"], v["rubric"], v["options"], v["abstention_ids"])
    h2 = decision.rubric_hash(v["rubric_id"], v["rubric"], v["options"], v["abstention_ids"])
    assert h1 == h2 and len(h1) == 64

    with pytest.raises(ValueError, match="duplicate option"):
        decision.validate_request({**req, "options": [opts[0], opts[0]]})
    with pytest.raises(ValueError, match="abstention_ids"):
        decision.validate_request({**req, "abstention_ids": ["missing"]})
    with pytest.raises(ValueError, match="at least one option to abstain"):  # never a guessed option where nothing matches
        decision.validate_request({**req, "abstention_ids": []})
    with pytest.raises(ValueError, match="backend_policy"):
        decision.validate_request({**req, "backend_policy": "unknown"})


def test_rules_backend_block_unique_ambiguous_and_dsl():
    opts = _base_options(3)
    rb = decision.RulesBackend()

    # Fail-closed abstention pattern takes priority even if an alias also matches
    res_block = rb.decide({
        "rubric_id": "intent", "rubric": "r", "options": opts,
        "abstention_ids": ["clarify", "unsupported"],
        "input_text": "alias0 with forbidden_prob",
    })
    assert res_block["choice"] == "unsupported"
    assert res_block["probability"] is None
    assert res_block["span_verified"] is True
    assert res_block["evidence_span"] == "forbidden_prob"

    # An alias stands whole: `ac` is not read inside `accept`; the span is the input's own text
    word = {"rubric_id": "w", "rubric": "r", "abstention_ids": ["clarify"],
            "options": [{"id": "x", "desc": "x", "aliases": ["ac"]}, {"id": "clarify", "desc": "c"}]}
    assert rb.decide({**word, "input_text": "please accept"})["choice"] == "clarify"
    hit = rb.decide({**word, "input_text": "the AC unit"})
    assert (hit["choice"], hit["evidence_span"], hit["span_verified"]) == ("x", "AC", True)
    assert rb.decide({**word, "input_text": "ＡＣ unit"})["span_verified"] is False  # found after NFKC, not as written

    # Unique match resolves deterministically
    res_ok = rb.decide({
        "rubric_id": "intent", "rubric": "r", "options": opts,
        "abstention_ids": ["clarify", "unsupported"],
        "input_text": "please run alias1",
    })
    assert res_ok["choice"] == "opt_1"
    assert res_ok["evidence_span"] == "alias1"

    # Ambiguous match (2 hits) -> resolve returns None, decide falls back to clarify
    amb_req = decision.validate_request({
        "rubric_id": "intent", "rubric": "r", "options": opts,
        "abstention_ids": ["clarify", "unsupported"],
        "input_text": "both alias0 and alias1",
    })
    assert rb.resolve(amb_req) is None
    assert rb.decide(amb_req)["choice"] == "clarify"

    # Standalone rules DSL integration
    dsl = 'in hit: match "alpha"\nh1 u: all(hit)\nh2 v: all(u)\nout opt_2: 1*v\n'
    res_dsl = rb.decide({
        "rubric_id": "intent", "rubric": "r", "options": opts,
        "abstention_ids": ["clarify", "unsupported"],
        "input_text": "alpha signal",
        "rules_dsl": dsl,
    })
    assert res_dsl["choice"] == "opt_2"


def test_probe_backend_binary_and_multiclass(tmp_path):
    # Binary cond/threshold probe
    bin_path = tmp_path / "bin_probe.npz"
    np.savez(bin_path, cond=np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32), threshold=np.array([0.5, 0.5], dtype=np.float32))
    pb_bin = decision.ProbeBackend(
        bin_path,
        layer=1,
        hidden_fn=lambda text, _layer: np.array([0.0, 1.0] if "yes" in text else [0.0, 0.0], dtype=np.float32),
    )
    bin_req = {
        "rubric_id": "gate", "rubric": "gate",
        "options": [{"id": "activate", "desc": "Activate"}, {"id": "bypass", "desc": "Bypass"}],
        "abstention_ids": ["bypass"],
        "input_text": "yes please",
    }
    assert pb_bin.decide(bin_req)["choice"] == "activate"
    assert pb_bin.decide({**bin_req, "input_text": "no thanks"})["choice"] == "bypass"

    # Multiclass probe with min_margin abstention
    mc_path = tmp_path / "mc_probe.npz"
    np.savez(
        mc_path,
        weights=np.array([[2.0, 0.0], [0.0, 2.0], [0.0, 0.0]], dtype=np.float32),
        bias=np.array([0.0, 0.0, -5.0], dtype=np.float32),
        labels=np.array(["a", "b", "clarify"]),
        min_margin=np.array(0.5, dtype=np.float32),
    )
    pb_mc = decision.ProbeBackend(
        mc_path,
        hidden_fn=lambda text, _layer: np.array([1.0, 0.0] if text == "A" else [1.0, 0.9], dtype=np.float32),
    )
    mc_req = {
        "rubric_id": "mc", "rubric": "mc",
        "options": [{"id": "a", "desc": "A"}, {"id": "b", "desc": "B"}, {"id": "clarify", "desc": "Clarify"}],
        "abstention_ids": ["clarify"],
        "input_text": "A",
    }
    r_a = pb_mc.decide(mc_req)
    assert r_a["choice"] == "a" and r_a["probability"] is None and r_a["top2_margin"] == 2.0
    r_tie = pb_mc.decide({**mc_req, "input_text": "tie"})
    assert r_tie["choice"] == "clarify"


def test_readout_1tok_cap_caching_and_scores():
    calls = []

    def fake_logits(sys_msg, user_msg, letters):
        calls.append((sys_msg, user_msg, tuple(letters)))
        return [1.0, 4.5, 0.5, -1.0][: len(letters)]

    backend = decision.Readout1TokBackend(logit_fn=fake_logits)
    ok_req = {
        "rubric_id": "intent", "rubric": "Pick one",
        "options": [{"id": "a", "desc": "A"}, {"id": "b", "desc": "B"}, {"id": "clarify", "desc": "C"}],
        "abstention_ids": ["clarify"],
        "input_text": "hello",
    }
    r1 = backend.decide(ok_req)
    r2 = backend.decide({**ok_req, "input_text": "world"})
    assert r1["choice"] == "b"
    assert r1["top2_margin"] == 3.5
    assert r1["probability"] is None
    assert r2["choice"] == "b"
    # Rubric cache registry tracks reuse across queries
    assert backend._cache_registry[r1["rubric_sha256"]]["hits"] == 1
    # A skill is read before the rubric under its own cache; the rubric's hash does not change
    r3 = backend.decide({**ok_req, "skill": "  How to read the requests.\n"})
    assert calls[-1][0].startswith("How to read the requests.\n\nPick one") and not calls[0][0].startswith("How")
    assert r3["rubric_sha256"] == r1["rubric_sha256"] and len(backend._cache_registry) == 2
    with pytest.raises(ValueError, match="skill must be a string"):
        backend.decide({**ok_req, "skill": ["x"]})

    # Hard cap K > 8 must raise ValueError
    too_many = {
        "rubric_id": "big", "rubric": "Pick one",
        "options": [{"id": f"c{i}", "desc": f"Choice {i}"} for i in range(9)],
        "abstention_ids": ["c0"],
        "input_text": "hello",
    }
    with pytest.raises(ValueError, match="refuses 9 options"):
        backend.decide(too_many)


def test_two_stage_readout_shortlists_30_options_and_abstains_on_miss():
    seen_letter_counts = []

    def fake_logits(_sys_msg, user_msg, letters):
        seen_letter_counts.append(len(letters))
        # Prefer first shortlisted candidate when query mentions unit_17
        scores = [-2.0] * len(letters)
        if "unit_17" in user_msg:
            scores[0] = 5.0
        else:
            scores[-1] = 5.0
        return scores

    readout = decision.Readout1TokBackend(logit_fn=fake_logits)
    two_stage = decision.TwoStageReadoutBackend(readout, top_m=5)

    opts = [
        {"id": f"unit_{i:02d}", "desc": f"Equipment sector {i:02d}", "aliases": [f"sector-{i:02d}", f"unit_{i:02d}"]}
        for i in range(30)
    ] + [
        {"id": "clarify", "desc": "Clarify", "aliases": []},
        {"id": "unsupported", "desc": "Unsupported", "aliases": []},
    ]
    req = {
        "rubric_id": "asset", "rubric": "Pick target asset",
        "options": opts, "abstention_ids": ["clarify", "unsupported"],
        "input_text": "check load for unit_17 tomorrow",
    }
    res = two_stage.decide(req)
    assert res["choice"] == "unit_17"
    assert res["backend"] == "two_stage_readout"
    assert res["probability"] is None
    assert "unit_17" in res["candidates_considered"]
    assert len(res["candidates_considered"]) <= 5
    assert seen_letter_counts == [len(res["candidates_considered"]) + 2]

    # Completely unrelated query must abstain without guessing
    miss_res = two_stage.decide({**req, "input_text": "completely unrelated topic xyz"})
    assert miss_res["choice"] == "clarify"
    assert miss_res["candidates_considered"] == []


def test_encoder_student_manifest_verification_and_inference(tmp_path):
    sub = tmp_path / "intent"
    sub.mkdir()
    weights = sub / "model.safetensors"
    weights.write_bytes(b"stub-safetensors-bytes")
    sha = hashlib.sha256(weights.read_bytes()).hexdigest()

    manifest = {
        "schema": decision.STUDENT_MANIFEST_SCHEMA,
        "text_format": "nfkc-no-whitespace-v1",
        "max_tokens": 128,
        "decisions": {
            "intent": {
                "path": "intent",
                "options": ["a", "b", "clarify"],
                "weights_sha256": sha,
            }
        },
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    observed_inputs = []

    def fake_infer(rid, norm_text, _spec):
        observed_inputs.append((rid, norm_text))
        return ("a", 2.25)

    st = decision.EncoderStudentBackend(tmp_path, infer_fn=fake_infer)
    req = {
        "rubric_id": "intent", "rubric": "r",
        "options": [{"id": "a", "desc": "A"}, {"id": "b", "desc": "B"}, {"id": "clarify", "desc": "C"}],
        "abstention_ids": ["clarify"],
        "input_text": "　３ 時間　先 ",
    }
    res = st.decide(req)
    assert res["choice"] == "a"
    assert res["top2_margin"] == 2.25
    assert res["probability"] is None
    assert observed_inputs == [("intent", "3時間先")]

    # Catalog mismatch fails closed
    with pytest.raises(ValueError, match="options mismatch"):
        st.decide({**req, "options": [{"id": "a", "desc": "A"}, {"id": "clarify", "desc": "C"}]})

    # A manifest without a checksum is refused
    manifest["decisions"]["intent"].pop("weights_sha256")
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="no weights_sha256"):
        decision.EncoderStudentBackend(tmp_path, infer_fn=fake_infer)
    manifest["decisions"]["intent"]["weights_sha256"] = sha
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    # Tampered weights fail SHA-256 check on load
    weights.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="checksum mismatch"):
        decision.EncoderStudentBackend(tmp_path, infer_fn=fake_infer)


def test_decision_router_auto_matrix_and_cli_determinism(tmp_path, monkeypatch):
    # Router auto-selection across small, large, and student-backed rubrics
    readout = decision.Readout1TokBackend(logit_fn=lambda _s, _u, letters: [5.0 if i == 0 else 0.0 for i in range(len(letters))])
    router = decision.DecisionRouter(readout_backend=readout)

    small_req = {
        "rubric_id": "small", "rubric": "r",
        "options": [{"id": "x", "desc": "X"}, {"id": "y", "desc": "Y"}, {"id": "clarify", "desc": "C"}],
        "abstention_ids": ["clarify"],
        "input_text": "pick something",
    }
    assert router.decide(small_req)["backend"] == "readout_1tok"

    large_opts = [{"id": f"k{i}", "desc": f"Item {i}", "aliases": [f"k{i}"]} for i in range(12)] + [
        {"id": "clarify", "desc": "Clarify", "aliases": []}
    ]
    large_req = {
        "rubric_id": "large", "rubric": "r",
        "options": large_opts, "abstention_ids": ["clarify"],
        "input_text": "look at k3",
    }
    # Rules uniquely resolves k3 before readout
    assert router.decide(large_req)["backend"] == "rules"
    # Ambiguous multi-hit falls through to two_stage_readout
    assert router.decide({**large_req, "input_text": "compare k3 and k4"})["backend"] == "two_stage_readout"

    # CLI inspect and run produce identical bytes across repeated invocations
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps({"rubrics": [small_req, large_req]}), encoding="utf-8")
    out_rep1 = tmp_path / "rep1.json"
    out_rep2 = tmp_path / "rep2.json"

    for out_p in (out_rep1, out_rep2):
        monkeypatch.setattr(sys, "argv", ["kestrom", "decision", "inspect", str(spec_path), "--out", str(out_p)])
        k.main()
    assert out_rep1.read_bytes() == out_rep2.read_bytes()
    rep_obj = json.loads(out_rep1.read_text(encoding="utf-8"))
    assert rep_obj["verdict"] == "PASS"
    assert rep_obj["rubrics"][0]["recommended_backend"] == "readout_1tok"
    assert rep_obj["rubrics"][1]["recommended_backend"] == "two_stage_readout"

    inputs_path = tmp_path / "inputs.json"
    inputs_path.write_text(json.dumps([
        {"id": "q1", "rubric_id": "large", "text": "check k7"},
        {"id": "q2", "rubric_id": "large", "text": "unknown item"},
    ]), encoding="utf-8")
    out_j1 = tmp_path / "out1.jsonl"
    out_j2 = tmp_path / "out2.jsonl"
    for out_j in (out_j1, out_j2):
        monkeypatch.setattr(sys, "argv", ["kestrom", "decision", "run", str(spec_path), str(inputs_path), str(out_j), "--backend", "rules"])
        k.main()
    assert out_j1.read_bytes() == out_j2.read_bytes()
    rows = [json.loads(line) for line in out_j1.read_text(encoding="utf-8").splitlines()]
    assert [r["choice"] for r in rows] == ["k7", "clarify"]
    assert all(r["probability"] is None for r in rows)
