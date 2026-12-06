"""NumPy-only tests for kestrom.kb and kestrom.serve (indexing, graph resolution, rule eval, OpenAI gateway)."""
from __future__ import annotations

import ast
import http.server
import json
import socketserver
import threading
import urllib.request
from pathlib import Path

import pytest

from kestrom import kb, serve


def _write_sample_kb(root: Path) -> None:
    (root / "docs").mkdir(parents=True, exist_ok=True)
    (root / "tables").mkdir(parents=True, exist_ok=True)
    (root / "rules").mkdir(parents=True, exist_ok=True)

    (root / "docs" / "core.md").write_text(
        "---\n"
        "id: company_core\n"
        "title: 社内共通ポリシー\n"
        "always_include: true\n"
        "---\n"
        "社内規程の数値は必ず規定表を根拠とし、推測で補わないこと。\n",
        encoding="utf-8",
    )
    (root / "docs" / "remote_v1.md").write_text(
        "---\n"
        "id: remote_work_v1\n"
        "title: リモートワーク規程 v1\n"
        "---\n"
        "リモートワークの上限は週2日、月額手当は3000円です。\n",
        encoding="utf-8",
    )
    (root / "docs" / "remote_v2.md").write_text(
        "---\n"
        "id: remote_work_v2\n"
        "title: リモートワーク規程 v2\n"
        "supersedes: remote_work_v1\n"
        "valid_from: \"2026-01-01\"\n"
        "---\n"
        "改訂後のリモートワーク上限は週4日、月額手当は5000円です。\n",
        encoding="utf-8",
    )
    (root / "docs" / "remote_exception.md").write_text(
        "---\n"
        "id: remote_work_exc\n"
        "title: 育児・介護リモートワーク特例\n"
        "exception_of: remote_work_v2\n"
        "---\n"
        "育児または介護の対象者はフルリモート（週5日）が可能で、月額手当は8000円です。\n",
        encoding="utf-8",
    )
    (root / "docs" / "expired.md").write_text(
        "---\n"
        "id: campaign_2025\n"
        "title: 2025年末キャンペーン\n"
        "valid_until: \"2025-12-31\"\n"
        "---\n"
        "期間限定ポイント還元キャンペーン（2025年終了）。\n",
        encoding="utf-8",
    )
    (root / "tables" / "equipment.csv").write_text(
        "floor,tenant,hours,ac_kw\n"
        "3F,桜コンサルティング,09:00-18:00,18\n"
        "9F,サーバー室,24時間,6\n",
        encoding="utf-8",
    )
    (root / "tables" / "equipment.meta.json").write_text(
        json.dumps({"id": "equipment_specs", "title": "ビル設備定格表"}, ensure_ascii=False),
        encoding="utf-8",
    )
    (root / "rules" / "shipping.rule.json").write_text(
        json.dumps(
            {
                "id": "shipping_fee_rule",
                "title": "配送料計算ルール",
                "kind": "rule",
                "clause": "配送規定第4条",
                "description": "地域区分・重量・会員種別・購入金額から配送料を計算する。",
                "inputs": {
                    "region": {
                        "type": "enum",
                        "description": "配送地域",
                        "choices": ["本州", "北海道・沖縄"],
                        "aliases": {"東京": "本州", "大阪": "本州", "沖縄": "北海道・沖縄"},
                    },
                    "weight_kg": {"type": "number", "description": "重量(kg)", "unit": "kg"},
                    "member": {
                        "type": "enum",
                        "description": "会員区分",
                        "choices": ["一般", "プレミアム"],
                        "default": "一般",
                    },
                    "order_yen": {"type": "int", "description": "購入金額(円)", "default": 0},
                },
                "tables": {
                    "base_fee": {
                        "key": "weight_kg",
                        "rows": [
                            {"hi": 5, "hi_incl": True, "value": "600 if region == '本州' else 1200", "clause": "別表1(5kg以下)"},
                            {"lo": 5, "lo_incl": False, "value": "1000 if region == '本州' else 1800", "clause": "別表1(5kg超)"},
                        ],
                    }
                },
                "defs": {
                    "discount_rate": {
                        "expr": "0.5 if member == 'プレミアム' else 0",
                        "clause": "第4条2項(プレミアム半額)",
                    },
                    "raw_fee": {
                        "expr": "0 if order_yen >= 10000 else round_down(base_fee * (1 - discount_rate), 10)",
                        "clause": "第4条3項(1万円以上無料)",
                    },
                },
                "outputs": {
                    "shipping_fee_yen": {"expr": "raw_fee"},
                },
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def test_build_index_incremental_and_graph_resolution(tmp_path: Path) -> None:
    kb_dir = tmp_path / "kb"
    db_path = tmp_path / "kb.sqlite"
    _write_sample_kb(kb_dir)

    rep1 = kb.build_index(kb_dir, db_path, use_dense=False)
    assert rep1["added"] == 7
    assert rep1["updated"] == 0
    assert rep1["removed"] == 0

    rep2 = kb.build_index(kb_dir, db_path, use_dense=False)
    assert rep2["added"] == 0
    assert rep2["unchanged"] == 7

    # Supersedes chain + exception_of attachment
    res_remote = kb.query_kb(db_path, "リモートワークの上限と月額手当は？", as_of="2026-12-06")
    assert res_remote["band"] != "bypass"
    hit_ids = [h["doc_id"] for h in res_remote["hits"]]
    assert "remote_work_v2" in hit_ids
    assert "remote_work_v1" not in hit_ids
    assert "remote_work_exc" in hit_ids
    core_ids = [c["doc_id"] for c in res_remote["core_docs"]]
    assert "company_core" in core_ids

    # Expired document filtered out
    res_exp = kb.query_kb(db_path, "期間限定ポイント還元キャンペーン", as_of="2026-12-06")
    assert all(h["doc_id"] != "campaign_2025" for h in res_exp["hits"])

    # Table row extraction
    res_tbl = kb.query_kb(db_path, "9F サーバー室の空調定格は？", as_of="2026-12-06")
    tbl_hits = [h for h in res_tbl["hits"] if h["doc_id"] == "equipment_specs"]
    assert tbl_hits
    assert any(r["floor"] == "9F" and r["ac_kw"] == "6" for r in tbl_hits[0]["rows"])

    # Incremental update: add v3 superseding v2, delete expired.md
    (kb_dir / "docs" / "remote_v3.md").write_text(
        "---\n"
        "id: remote_work_v3\n"
        "title: リモートワーク規程 v3\n"
        "supersedes: remote_work_v2\n"
        "---\n"
        "最新改訂により月額手当は7500円です。\n",
        encoding="utf-8",
    )
    (kb_dir / "docs" / "expired.md").unlink()
    rep3 = kb.build_index(kb_dir, db_path, use_dense=False)
    assert rep3["added"] == 1
    assert rep3["removed"] == 1
    assert rep3["unchanged"] == 6

    res_v3 = kb.query_kb(db_path, "リモートワークの手当は？", as_of="2026-12-06")
    v3_ids = [h["doc_id"] for h in res_v3["hits"]]
    assert "remote_work_v3" in v3_ids
    assert "remote_work_v2" not in v3_ids
    assert "remote_work_v1" not in v3_ids


def test_deterministic_rule_eval_and_ast_safety(tmp_path: Path) -> None:
    kb_dir = tmp_path / "kb"
    _write_sample_kb(kb_dir)
    rule = kb.load_structured(kb_dir / "rules" / "shipping.rule.json")

    # Alias + NFKC enum + Fraction arithmetic
    out_ok = kb.eval_rule(rule, {"region": "東京", "weight_kg": "6.5kg", "member": "プレミアム", "order_yen": 5000})
    assert out_ok["status"] == "ok"
    assert out_ok["inputs"]["region"] == "本州"
    assert out_ok["outputs"]["shipping_fee_yen"] == 500
    assert "第4条2項(プレミアム半額)" in out_ok["applied_clauses"]

    # Free shipping threshold
    out_free = kb.eval_rule(rule, {"region": "沖縄", "weight_kg": 8, "order_yen": 12000})
    assert out_free["status"] == "ok"
    assert out_free["outputs"]["shipping_fee_yen"] == 0

    # Missing required inputs
    out_miss = kb.eval_rule(rule, {"member": "一般"})
    assert out_miss["status"] == "missing_inputs"
    assert set(out_miss["missing"]) == {"region", "weight_kg"}

    # Safe expression calculator and disallowed AST rejection
    assert kb.eval_safe_expr("round_up(125 * 1.1, 10)") == 140
    with pytest.raises(kb.RuleError):
        kb.eval_safe_expr("__import__('os').system('echo bad')")


def test_fallback_yaml_parser_handles_nested_rules() -> None:
    yaml_text = """
id: fee_rule
title: テスト料金規則
kind: rule
tags: [billing, test]
inputs:
  region:
    type: enum
    choices: [A, B]
  amount:
    type: int
outputs:
  total:
    expr: "amount + (100 if region == 'A' else 200)"
"""
    parsed = kb._fallback_yaml_load(yaml_text)
    assert parsed["id"] == "fee_rule"
    assert parsed["tags"] == ["billing", "test"]
    assert parsed["inputs"]["region"]["choices"] == ["A", "B"]
    res = kb.eval_rule(parsed, {"region": "A", "amount": 500})
    assert res["status"] == "ok"
    assert res["outputs"]["total"] == 600


def test_openai_gateway_serve_e2e_with_mock_upstream(tmp_path: Path) -> None:
    kb_dir = tmp_path / "kb"
    _write_sample_kb(kb_dir)
    captured_requests: list[dict] = []

    class MockUpstream(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or "0")
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            captured_requests.append(payload)

            if payload.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                chunk = {"id": "c1", "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {"content": "stream-ok"}}]}
                self.wfile.write(f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode("utf-8"))
                self.wfile.flush()
                return

            first_msg = payload["messages"][0]["content"]
            if "Extract input values for the rule" in first_msg:
                if "7kg" in first_msg:
                    reply = '<think>extracting</think>\n{"region": "東京", "weight_kg": 7, "member": "プレミアム", "order_yen": 3000}'
                else:
                    reply = '{"region": null, "weight_kg": null}'
            else:
                reply = f"SYS_LEN={len(first_msg)} HAS_VERIFIED={'[VERIFIED_RULE_RESULT]' in first_msg}"
            body = json.dumps(
                {
                    "id": "chatcmpl-mock",
                    "object": "chat.completion",
                    "model": payload.get("model", "mock"),
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": reply}, "finish_reason": "stop"}],
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    class MockServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
        daemon_threads = True

    up = MockServer(("127.0.0.1", 0), MockUpstream)
    up_thread = threading.Thread(target=up.serve_forever, daemon=True)
    up_thread.start()
    up_port = up.server_address[1]

    state = serve.GatewayState(
        kb_dir,
        f"http://127.0.0.1:{up_port}",
        model_name="qwen4-kb",
        use_dense=False,
    )
    gw, _gw_thread, stop_ev = serve.start_server(state, host="127.0.0.1", port=0, watch=False)
    gw_port = gw.server_address[1]
    base = f"http://127.0.0.1:{gw_port}"

    def _req(method: str, path: str, body: dict | None = None):
        data = json.dumps(body).encode("utf-8") if body is not None else None
        hdrs = {"Content-Type": "application/json"} if body is not None else {}
        r = urllib.request.Request(base + path, data=data, headers=hdrs, method=method)
        with urllib.request.urlopen(r, timeout=10) as resp:
            return resp.status, dict(resp.headers.items()), resp.read().decode("utf-8")

    try:
        st, _, raw = _req("GET", "/health")
        assert st == 200
        assert json.loads(raw)["total_docs"] == 7

        st, _, raw = _req("GET", "/v1/models")
        assert st == 200
        assert json.loads(raw)["data"][0]["id"] == "qwen4-kb"

        # 1. Bypass on out-of-scope query (forwards unmodified)
        captured_requests.clear()
        st, hdrs, raw = _req(
            "POST",
            "/v1/chat/completions",
            {"model": "qwen4-kb", "messages": [{"role": "user", "content": "Write quicksort in Python."}]},
        )
        assert st == 200
        assert hdrs.get("x-kestrom-kb-band") == "bypass"
        assert len(captured_requests) == 1
        assert captured_requests[0]["messages"] == [{"role": "user", "content": "Write quicksort in Python."}]

        # 2. Structured rule 1-shot extraction + deterministic calc
        captured_requests.clear()
        st, hdrs, raw = _req(
            "POST",
            "/v1/chat/completions",
            {
                "model": "qwen4-kb",
                "messages": [{"role": "user", "content": "東京に7kgの荷物をプレミアム会員・注文3000円で送る配送料計算ルールを教えて"}],
            },
        )
        assert st == 200
        assert hdrs.get("x-kestrom-kb-band") in ("soft", "strong")
        assert "shipping_fee_rule" in (hdrs.get("x-kestrom-kb-docs") or "")
        assert len(captured_requests) == 2  # 1-shot extraction + final generation
        final_sys = captured_requests[-1]["messages"][0]["content"]
        assert "[VERIFIED_RULE_RESULT" in final_sys
        assert '"shipping_fee_yen": 500' in final_sys

        # 3. Missing inputs case
        captured_requests.clear()
        st, hdrs, _ = _req(
            "POST",
            "/v1/chat/completions",
            {"model": "qwen4-kb", "messages": [{"role": "user", "content": "配送料計算ルールで送料を出して"}]},
        )
        assert st == 200
        assert "[MISSING_RULE_INPUTS" in captured_requests[-1]["messages"][0]["content"]

        # 4. SSE streaming
        st, hdrs, raw = _req(
            "POST",
            "/v1/chat/completions",
            {"model": "qwen4-kb", "stream": True, "messages": [{"role": "user", "content": "リモートワークの上限は？"}]},
        )
        assert st == 200
        assert "stream-ok" in raw

        # 5. Live update + /kb/reindex
        (kb_dir / "docs" / "remote_v3.md").write_text(
            "---\nid: remote_work_v3\ntitle: リモートワーク規程 v3\nsupersedes: remote_work_v2\n---\n最新手当は9000円です。\n",
            encoding="utf-8",
        )
        st, _, raw = _req("POST", "/kb/reindex", {})
        assert st == 200
        assert json.loads(raw)["added"] == 1
        st, _, qraw = _req("POST", "/kb/query", {"question": "リモートワークの手当は？"})
        assert any(h["doc_id"] == "remote_work_v3" for h in json.loads(qraw)["hits"])
    finally:
        stop_ev.set()
        gw.shutdown()
        gw.server_close()
        up.shutdown()
        up.server_close()


def test_verify_license_boundary_clean() -> None:
    verify_dir = Path(__file__).resolve().parents[1] / "verify"
    for p in verify_dir.rglob("*.py"):
        tree = ast.parse(p.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not (alias.name == "kestrom" or alias.name.startswith("kestrom."))
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert not (mod == "kestrom" or mod.startswith("kestrom."))
