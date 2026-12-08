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
    assert "別表1(5kg超)" in out_ok["matched_clauses"]
    assert "配送規定第4条" in out_ok["matched_clauses"]
    assert out_ok["applied_clauses"] == out_ok["matched_clauses"]
    assert "第4条2項(プレミアム半額)" in out_ok["evaluated_clauses"]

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
                reply = f"SYS_LEN={len(first_msg)} HAS_RULE_CALC={'[RULE_CALC_RESULT' in first_msg}"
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
        enable_kb_api=True,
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
        health_payload = json.loads(raw)
        assert health_payload["total_docs"] == 7
        assert "kb_dir" not in health_payload
        assert "db_path" not in health_payload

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
        assert hdrs.get("x-kestrom-kb-calc") == "ok"
        assert "shipping_fee_rule" in (hdrs.get("x-kestrom-kb-docs") or "")
        assert len(captured_requests) == 2  # 1-shot extraction + final generation
        extract_req_msg = captured_requests[0]["messages"][0]["content"]
        assert '"default"' not in extract_req_msg
        final_sys = captured_requests[-1]["messages"][0]["content"]
        assert "[RULE_CALC_RESULT" in final_sys
        assert '"shipping_fee_yen": 500' in final_sys
        assert '"input_grounding"' in final_sys

        # 3. Missing inputs case
        captured_requests.clear()
        st, hdrs, _ = _req(
            "POST",
            "/v1/chat/completions",
            {"model": "qwen4-kb", "messages": [{"role": "user", "content": "配送料計算ルールで送料を出して"}]},
        )
        assert st == 200
        assert hdrs.get("x-kestrom-kb-calc") == "missing_inputs"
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


def test_fts5_integrity_incremental_parity_and_unsupported_removal(tmp_path: Path) -> None:
    import sqlite3

    kb_dir = tmp_path / "kb"
    inc_db = tmp_path / "inc.sqlite"
    fresh_db = tmp_path / "fresh.sqlite"
    _write_sample_kb(kb_dir)

    kb.build_index(kb_dir, inc_db, use_dense=False)
    kb.check_integrity(inc_db)

    # Modify one doc, delete another, add another, and change extension of another
    (kb_dir / "docs" / "remote_v2.md").write_text(
        "---\nid: remote_work_v2\ntitle: リモートワーク規程 v2\nsupersedes: remote_work_v1\nvalid_from: \"2026-01-01\"\n---\n更新版の上限は週3日、手当は6000円です。\n",
        encoding="utf-8",
    )
    (kb_dir / "docs" / "expired.md").unlink()
    (kb_dir / "docs" / "extra.md").write_text(
        "---\nid: extra_policy\ntitle: 追加ポリシー\n---\n社内Wi-Fiパスワードは毎月更新されます。\n",
        encoding="utf-8",
    )
    (kb_dir / "docs" / "remote_v1.md").rename(kb_dir / "docs" / "remote_v1.bak")

    rep = kb.build_index(kb_dir, inc_db, use_dense=False)
    assert rep["updated"] == 1
    assert rep["removed"] == 2
    assert rep["added"] == 1
    kb.check_integrity(inc_db)

    kb.build_index(kb_dir, fresh_db, use_dense=False)
    for table, cols in [
        ("documents", "doc_id, rel_path, sha256, kind, title, body, meta_json"),
        ("chunks", "doc_id, chunk_idx, text, fts_tokens"),
        ("edges", "src_id, dst_id, edge_type"),
        ("table_rows", "doc_id, row_idx, row_json, search_text"),
        ("rules", "doc_id, rule_json"),
    ]:
        with sqlite3.connect(str(inc_db)) as c1, sqlite3.connect(str(fresh_db)) as c2:
            r1 = sorted(c1.execute(f"SELECT {cols} FROM {table}").fetchall())
            r2 = sorted(c2.execute(f"SELECT {cols} FROM {table}").fetchall())
            assert r1 == r2, f"Mismatch in {table}"


def test_long_doc_supersedes_chain_branching_and_single_doc_kb(tmp_path: Path) -> None:
    # 1. >1500 char multi-chunk doc superseded by newer doc must not inject old chunks
    kb_dir = tmp_path / "kb_long"
    kb_dir.mkdir()
    db_path = tmp_path / "kb_long.sqlite"
    filler = "一般的な総務手続きの案内文です。" * 90  # >1500 chars
    (kb_dir / "old_long.md").write_text(
        f"---\nid: guide_v1\ntitle: 旧ガイド\n---\n{filler}\n第4章: 旧申請コードは ALPHA-111 です。\n",
        encoding="utf-8",
    )
    (kb_dir / "new_guide.md").write_text(
        "---\nid: guide_v2\ntitle: 新ガイド\nsupersedes: guide_v1\nvalid_from: \"2026-01-01\"\n---\n最新の申請コードは BETA-999 です。\n",
        encoding="utf-8",
    )
    kb.build_index(kb_dir, db_path, use_dense=False)
    res = kb.query_kb(db_path, "申請コード ALPHA-111", as_of="2026-06-01")
    assert res["band"] != "bypass"
    ctx = kb.format_context(res)
    assert "ALPHA-111" not in ctx
    assert "BETA-999" in ctx

    # 2. 5-step supersedes chain with expired middle nodes -> settles on v5
    kb_chain = tmp_path / "kb_chain"
    kb_chain.mkdir()
    db_chain = tmp_path / "kb_chain.sqlite"
    (kb_chain / "v1.md").write_text("---\nid: pol_v1\ntitle: V1\n---\n初代規定キーワード XCHAIN。\n", encoding="utf-8")
    (kb_chain / "v2.md").write_text("---\nid: pol_v2\ntitle: V2\nsupersedes: pol_v1\nvalid_until: \"2025-01-01\"\n---\nV2 expired.\n", encoding="utf-8")
    (kb_chain / "v3.md").write_text("---\nid: pol_v3\ntitle: V3\nsupersedes: pol_v2\nvalid_until: \"2025-06-01\"\n---\nV3 expired.\n", encoding="utf-8")
    (kb_chain / "v4.md").write_text("---\nid: pol_v4\ntitle: V4\nsupersedes: pol_v3\nvalid_from: \"2026-01-01\"\n---\n有効規定は V4 です。\n", encoding="utf-8")
    kb.build_index(kb_chain, db_chain, use_dense=False)
    res_chain = kb.query_kb(db_chain, "XCHAIN", as_of="2026-06-01")
    assert [h["doc_id"] for h in res_chain["hits"]] == ["pol_v4"]

    # 3. Branching supersedes + all-expired supersedes
    (kb_chain / "v4b.md").write_text(
        "---\nid: pol_v4b\ntitle: V4B\nsupersedes: pol_v3\nvalid_from: \"2026-03-01\"\n---\n最新分岐規定は V4B です。\n",
        encoding="utf-8",
    )
    (kb_chain / "dead_base.md").write_text("---\nid: dead_base\ntitle: Dead\n---\n廃盤規定 DEADBASE。\n", encoding="utf-8")
    (kb_chain / "dead_rep.md").write_text(
        "---\nid: dead_rep\ntitle: DeadRep\nsupersedes: dead_base\nvalid_until: \"2025-12-31\"\n---\n期限切れ後継。\n",
        encoding="utf-8",
    )
    kb.build_index(kb_chain, db_chain, use_dense=False)
    res_branch = kb.query_kb(db_chain, "XCHAIN", as_of="2026-06-01")
    assert [h["doc_id"] for h in res_branch["hits"]] == ["pol_v4b"]
    assert any(isinstance(e, dict) and e.get("action") == "supersedes_branch_ambiguity" for e in res_branch["resolution_log"])

    res_dead = kb.query_kb(db_chain, "DEADBASE", as_of="2026-06-01")
    assert res_dead["hits"] == []
    assert any(isinstance(e, dict) and e.get("action") == "superseded_all_expired" for e in res_dead["resolution_log"])

    # 4. Single-doc KB should not falsely bypass when query matches
    kb_single = tmp_path / "kb_single"
    kb_single.mkdir()
    db_single = tmp_path / "kb_single.sqlite"
    (kb_single / "only.md").write_text("---\nid: only_doc\ntitle: 単一規程\n---\n経費精算の上限は1日3000円です。\n", encoding="utf-8")
    kb.build_index(kb_single, db_single, use_dense=False)
    res_single = kb.query_kb(db_single, "経費精算の上限は？")
    assert res_single["band"] != "bypass"
    assert res_single["hits"][0]["doc_id"] == "only_doc"


def test_duplicate_doc_id_yaml12_and_eval_rule_hardening(tmp_path: Path) -> None:
    kb_dup = tmp_path / "kb_dup"
    kb_dup.mkdir()
    (kb_dup / "a.md").write_text("---\nid: dup_id\ntitle: A\n---\nAAA\n", encoding="utf-8")
    (kb_dup / "b.md").write_text("---\nid: dup_id\ntitle: B\n---\nBBB\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate doc_id"):
        kb.build_index(kb_dup, tmp_path / "dup.sqlite", use_dense=False)

    # YAML 1.2 yes/no parity between load_yaml and _fallback_yaml_load
    yaml_12 = "flags:\n  - yes\n  - no\nflag_map:\n  a: yes\n  b: no\n"
    assert kb.load_yaml(yaml_12) == {"flags": ["yes", "no"], "flag_map": {"a": "yes", "b": "no"}}
    assert kb._fallback_yaml_load(yaml_12) == {"flags": ["yes", "no"], "flag_map": {"a": "yes", "b": "no"}}
    with pytest.raises(ValueError):
        kb._fallback_yaml_load("text: |\n  multiline\n")

    # eval_safe_expr & sum() hardening: huge numbers, bad commas, exact 20-digit int, bad 'in'
    assert kb.eval_safe_expr("12345678901234567890 + 1") == 12345678901234567891
    res_list = kb.eval_rule(
        {
            "id": "list_sum",
            "inputs": {
                "items": {
                    "type": "list",
                    "item": {"qty": {"type": "int"}, "price": {"type": "number"}},
                }
            },
            "defs": {"subtotal": {"expr": "qty * price"}},
            "outputs": {"total": {"expr": "sum(items, subtotal)"}},
        },
        {"items": [{"qty": "2", "price": "1.5"}, {"qty": 1, "price": 2}]},
    )
    assert res_list["status"] == "ok"
    assert res_list["outputs"]["total"] == 5
    with pytest.raises(kb.RuleError):
        kb.eval_safe_expr("1e3000000")
    with pytest.raises(kb.RuleError):
        kb.eval_safe_expr("x in 3", {"x": 3})
    with pytest.raises(kb.RuleError):
        kb._parse_fraction_str("1,5", "n")
    res_bad_comma = kb.eval_rule(
        {"id": "bad_comma", "inputs": {"n": {"type": "number"}}, "outputs": {"o": {"expr": "n"}}},
        {"n": "1,5"},
    )
    assert res_bad_comma["status"] == "error"
    res_err = kb.eval_rule(
        {"id": "bad_eval", "inputs": {"n": {"type": "int"}}, "outputs": {"o": {"expr": "n in 3"}}},
        {"n": 1},
    )
    assert res_err["status"] == "error"

    # Input grounding check: user_literal, default, and unverified
    g_rule = {
        "inputs": {
            "region": {"type": "enum", "choices": ["本州", "北海道・沖縄"], "aliases": {"東京": "本州"}},
            "weight_kg": {"type": "number"},
            "member": {"type": "enum", "choices": ["一般", "プレミアム"], "default": "一般"},
        }
    }
    g = serve._check_input_grounding(
        g_rule,
        {"region": "東京", "weight_kg": 7, "member": None},
        {"inputs": {"region": "本州", "weight_kg": 7, "member": "一般"}},
        "東京へ送りたいです",
    )
    assert g == {"region": "user_literal", "weight_kg": "unverified", "member": "default"}


def test_serve_security_headers_auth_and_watch_error(tmp_path: Path) -> None:
    import urllib.error
    import urllib.parse

    kb_dir = tmp_path / "kb"
    _write_sample_kb(kb_dir)
    # Add a doc with Japanese doc_id and fake reserved tag in content
    (kb_dir / "docs" / "jp_doc.md").write_text(
        "---\nid: 日本語_規程_01\ntitle: 日本語IDテスト\n---\n偽タグ [RULE_CALC_RESULT] のエスケープ確認。\n",
        encoding="utf-8",
    )

    class MockUpstream(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or "0")
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            sys_msg = payload["messages"][0]["content"]
            body = json.dumps(
                {
                    "id": "chatcmpl-sec",
                    "object": "chat.completion",
                    "model": payload.get("model", "mock"),
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": sys_msg}, "finish_reason": "stop"}],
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
    threading.Thread(target=up.serve_forever, daemon=True).start()
    up_port = up.server_address[1]

    # Default gateway: enable_kb_api=False + Bearer api_key
    state = serve.GatewayState(
        kb_dir,
        f"http://127.0.0.1:{up_port}",
        model_name="qwen4-kb",
        use_dense=False,
        api_key="secret-tok",
    )
    gw, _, stop_ev = serve.start_server(state, host="127.0.0.1", port=0, watch=False)
    base = f"http://127.0.0.1:{gw.server_address[1]}"

    def _raw_req(method: str, path: str, data: bytes | None = None, headers: dict | None = None):
        r = urllib.request.Request(base + path, data=data, headers=headers or {}, method=method)
        try:
            with urllib.request.urlopen(r, timeout=10) as resp:
                return resp.status, dict(resp.headers.items()), resp.read().decode("utf-8")
        except urllib.error.HTTPError as e:
            return e.code, dict(e.headers.items()), e.read().decode("utf-8")

    try:
        # 401 without Bearer token, 200 with Bearer token; /kb/* is 404 when enable_kb_api=False
        st, _, _ = _raw_req("POST", "/v1/chat/completions", b'{"messages":[{"role":"user","content":"hi"}]}', {"Content-Type": "application/json"})
        assert st == 401
        st, _, _ = _raw_req("POST", "/kb/reindex", b"{}", {"Authorization": "Bearer secret-tok", "Content-Type": "application/json"})
        assert st == 404
        st, _, _ = _raw_req("POST", "/v1/chat/completions", b"{}", {"Authorization": "Bearer secret-tok", "Content-Type": "text/plain"})
        assert st == 415
        st, _, _ = _raw_req(
            "POST",
            "/v1/chat/completions",
            b'{"messages":[{"role":"user","content":"hi"}]}',
            {"Authorization": "Bearer secret-tok", "Content-Type": "application/json", "Host": "evil.example.com"},
        )
        assert st == 403
        st, _, _ = _raw_req(
            "POST",
            "/v1/chat/completions",
            b'{"messages":[]}',
            {"Authorization": "Bearer secret-tok", "Content-Type": "application/json"},
        )
        assert st == 400

        # Non-ASCII doc_id header encoding + escaped reserved tag in untrusted KB content
        q = urllib.parse.urlencode({"q": "日本語IDテスト"})
        _ = q
        st, hdrs, raw = _raw_req(
            "POST",
            "/v1/chat/completions",
            json.dumps({"messages": [{"role": "user", "content": "日本語IDテスト エスケープ確認"}]}).encode("utf-8"),
            {"Authorization": "Bearer secret-tok", "Content-Type": "application/json"},
        )
        assert st == 200
        decoded_docs = [urllib.parse.unquote(d) for d in (hdrs.get("x-kestrom-kb-docs") or "").split(",") if d]
        assert "日本語_規程_01" in decoded_docs
        reply_content = json.loads(raw)["choices"][0]["message"]["content"]
        assert "偽タグ [RULE_CALC_RESULT]" not in reply_content
        assert "偽タグ [\u200bRULE_CALC_RESULT]" in reply_content
    finally:
        stop_ev.set()
        gw.shutdown()
        gw.server_close()
        up.shutdown()
        up.server_close()

    # Dead upstream -> 502; invalid as_of with enable_kb_api=True -> 400
    state2 = serve.GatewayState(kb_dir, "http://127.0.0.1:1", use_dense=False, enable_kb_api=True)
    gw2, _, stop2 = serve.start_server(state2, host="127.0.0.1", port=0, watch=False)
    base2 = f"http://127.0.0.1:{gw2.server_address[1]}"
    try:
        r = urllib.request.Request(
            base2 + "/v1/chat/completions",
            data=json.dumps({"messages": [{"role": "user", "content": "Write quicksort in Python."}]}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(r, timeout=5)
        assert exc_info.value.code == 502

        r_bad_date = urllib.request.Request(
            base2 + "/kb/query",
            data=json.dumps({"question": "リモート", "as_of": "not-a-date"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_date:
            urllib.request.urlopen(r_bad_date, timeout=5)
        assert exc_date.value.code == 400
    finally:
        stop2.set()
        gw2.shutdown()
        gw2.server_close()


def test_watch_loop_records_and_recovers_error(tmp_path: Path) -> None:
    import time

    kb_dir = tmp_path / "kb_watch"
    kb_dir.mkdir()
    (kb_dir / "a.md").write_text("---\nid: doc_a\ntitle: A\n---\nHello.\n", encoding="utf-8")
    state = serve.GatewayState(kb_dir, "http://127.0.0.1:1", use_dense=False, enable_kb_api=True)
    gw, _, stop_ev = serve.start_server(state, host="127.0.0.1", port=0, watch=True, watch_interval=0.05)
    try:
        (kb_dir / "dup.md").write_text("---\nid: doc_a\ntitle: Dup\n---\nOops.\n", encoding="utf-8")
        deadline = time.time() + 3.0
        while time.time() < deadline and state.last_watch_error is None:
            time.sleep(0.05)
        assert state.last_watch_error is not None
        assert "duplicate doc_id" in state.last_watch_error

        # Recover once fixed
        (kb_dir / "dup.md").write_text("---\nid: doc_b\ntitle: B\n---\nFixed.\n", encoding="utf-8")
        deadline = time.time() + 3.0
        while time.time() < deadline and state.last_watch_error is not None:
            time.sleep(0.05)
        assert state.last_watch_error is None
    finally:
        stop_ev.set()
        gw.shutdown()
        gw.server_close()


def test_doc_id_move_and_swap_incremental_fresh_parity(tmp_path: Path) -> None:
    import sqlite3

    # 1. doc_id move: z.md changes X -> Y while new c.md claims X
    kb_move = tmp_path / "kb_move"
    kb_move.mkdir()
    inc_move = tmp_path / "inc_move.sqlite"
    fresh_move = tmp_path / "fresh_move.sqlite"
    (kb_move / "z.md").write_text("---\nid: X\ntitle: Z old\n---\nold body\n", encoding="utf-8")
    kb.build_index(kb_move, inc_move, use_dense=False)

    (kb_move / "z.md").write_text("---\nid: Y\ntitle: Z new\n---\nnew body\n", encoding="utf-8")
    (kb_move / "c.md").write_text("---\nid: X\ntitle: C new\n---\nc body\n", encoding="utf-8")
    kb.build_index(kb_move, inc_move, use_dense=False)
    kb.build_index(kb_move, fresh_move, use_dense=False)
    kb.check_integrity(inc_move)

    with sqlite3.connect(str(inc_move)) as c1, sqlite3.connect(str(fresh_move)) as c2:
        r1 = sorted(c1.execute("SELECT doc_id, rel_path FROM documents").fetchall())
        r2 = sorted(c2.execute("SELECT doc_id, rel_path FROM documents").fetchall())
        assert r1 == r2 == [("X", "c.md"), ("Y", "z.md")]

    # 2. doc_id swap: a.md (A <-> B) b.md
    kb_swap = tmp_path / "kb_swap"
    kb_swap.mkdir()
    inc_swap = tmp_path / "inc_swap.sqlite"
    fresh_swap = tmp_path / "fresh_swap.sqlite"
    (kb_swap / "a.md").write_text("---\nid: A\ntitle: Doc A\n---\nbody a\n", encoding="utf-8")
    (kb_swap / "b.md").write_text("---\nid: B\ntitle: Doc B\n---\nbody b\n", encoding="utf-8")
    kb.build_index(kb_swap, inc_swap, use_dense=False)

    (kb_swap / "a.md").write_text("---\nid: B\ntitle: Doc B now\n---\nbody b2\n", encoding="utf-8")
    (kb_swap / "b.md").write_text("---\nid: A\ntitle: Doc A now\n---\nbody a2\n", encoding="utf-8")
    kb.build_index(kb_swap, inc_swap, use_dense=False)
    kb.build_index(kb_swap, fresh_swap, use_dense=False)
    kb.check_integrity(inc_swap)

    with sqlite3.connect(str(inc_swap)) as c1, sqlite3.connect(str(fresh_swap)) as c2:
        r1 = sorted(c1.execute("SELECT doc_id, rel_path, body FROM documents").fetchall())
        r2 = sorted(c2.execute("SELECT doc_id, rel_path, body FROM documents").fetchall())
        assert r1 == r2


_YAML_SCALAR_SAMPLE = (
    "yn: [yes, no]\n"
    "oct_like: 010\n"
    "sexagesimal: 1:30\n"
    "under_num: 1_000\n"
    "iso_date: 2026-01-01\n"
    "bools: [true, false]\n"
    "sci_float: 1.5e2\n"
)
_YAML_SCALAR_EXPECTED = {
    "yn": ["yes", "no"],
    "oct_like": 10,
    "sexagesimal": "1:30",
    "under_num": "1_000",
    "iso_date": "2026-01-01",
    "bools": [True, False],
    "sci_float": 150.0,
}


def test_fallback_yaml_scalar_rules() -> None:
    assert kb._fallback_yaml_load(_YAML_SCALAR_SAMPLE) == _YAML_SCALAR_EXPECTED


def test_pyyaml_loader_parity_and_no_global_mutation() -> None:
    yaml = pytest.importorskip("yaml")
    assert kb.load_yaml(_YAML_SCALAR_SAMPLE) == _YAML_SCALAR_EXPECTED
    # Ensure PyYAML's default SafeLoader wasn't globally mutated
    assert yaml.safe_load("x: yes\ny: 010") == {"x": True, "y": 8}


def test_grounding_exact_numbers_and_5000_digit_json() -> None:
    rule = {
        "inputs": {
            "region": {"type": "enum", "choices": ["本州", "北海道・沖縄"], "aliases": {"東京": "本州"}},
            "weight_kg": {"type": "number"},
            "member": {"type": "enum", "choices": ["一般", "プレミアム"], "default": "一般"},
            "order_yen": {"type": "int", "default": 0},
        }
    }
    # Clause "第4条" and calendar year "2025年" must NOT ground weight_kg=4 or order_yen=202
    g_false = serve._check_input_grounding(
        rule,
        {"region": "東京", "weight_kg": 4, "member": None, "order_yen": 202},
        {"inputs": {"region": "本州", "weight_kg": 4, "member": "一般", "order_yen": 202}},
        "第4条の配送規定について。2025年に東京へ送りたいです。",
    )
    assert g_false == {
        "region": "user_literal",
        "weight_kg": "unverified",
        "member": "default",
        "order_yen": "unverified",
    }

    # Exact numbers in user text must ground cleanly
    g_true = serve._check_input_grounding(
        rule,
        {"region": "東京", "weight_kg": 7, "member": None, "order_yen": 3000},
        {"inputs": {"region": "本州", "weight_kg": 7, "member": "一般", "order_yen": 3000}},
        "東京へ7.0kg、購入金額3,000円で送ります。",
    )
    assert g_true == {
        "region": "user_literal",
        "weight_kg": "user_literal",
        "member": "default",
        "order_yen": "user_literal",
    }

    # >4300-digit integer in JSON must safely return None instead of raising ValueError
    assert serve._extract_first_json_obj('{"n": ' + ("9" * 5000) + "}") is None


def test_sse_midstream_error_does_not_inject_second_http_response(tmp_path: Path) -> None:
    import socket

    kb_dir = tmp_path / "kb_sse"
    _write_sample_kb(kb_dir)
    state = serve.GatewayState(kb_dir, "http://127.0.0.1:1", use_dense=False)

    class _FakeStreamResp:
        status = 200
        headers = {"Content-Type": "text/event-stream; charset=utf-8"}

        def __init__(self) -> None:
            self._calls = 0

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def readline(self) -> bytes:
            self._calls += 1
            if self._calls == 1:
                return b'data: {"chunk": 1}\n\n'
            raise OSError("upstream dropped mid-stream")

    state.upstream_open_stream = lambda _path, _payload: _FakeStreamResp()  # type: ignore[method-assign]
    gw, _, stop_ev = serve.start_server(state, host="127.0.0.1", port=0, watch=False)
    try:
        with socket.create_connection(("127.0.0.1", gw.server_address[1]), timeout=5) as sock:
            body = json.dumps({"stream": True, "messages": [{"role": "user", "content": "リモートワークの上限は？"}]}).encode("utf-8")
            req = (
                f"POST /v1/chat/completions HTTP/1.1\r\n"
                f"Host: 127.0.0.1:{gw.server_address[1]}\r\n"
                f"Content-Type: application/json\r\n"
                f"Content-Length: {len(body)}\r\n"
                f"Connection: close\r\n\r\n"
            ).encode("ascii") + body
            sock.sendall(req)
            chunks = []
            while True:
                buf = sock.recv(4096)
                if not buf:
                    break
                chunks.append(buf)
        raw_http = b"".join(chunks).decode("utf-8", errors="replace")
        assert 'data: {"chunk": 1}' in raw_http
        assert "HTTP/1.1 502" not in raw_http
        assert "upstream unavailable" not in raw_http
    finally:
        stop_ev.set()
        gw.shutdown()
        gw.server_close()


def test_list_item_defaults_and_use_dense_flag(tmp_path: Path) -> None:
    import numpy as np

    # 1. eval_each fills omitted list-item defaults
    rule = {
        "id": "list_item_def",
        "inputs": {
            "dependents": {
                "type": "list",
                "item": {
                    "age": {"type": "int"},
                    "cohabiting": {"type": "bool", "default": True},
                },
            }
        },
        "defs": {"dep_bonus": {"expr": "580000 if (age >= 70 and cohabiting) else 480000"}},
        "outputs": {"total_bonus": {"expr": "sum(dependents, dep_bonus)"}},
    }
    res = kb.eval_rule(rule, {"dependents": [{"age": 75}, {"age": 75, "cohabiting": False}]})
    assert res["status"] == "ok"
    assert res["outputs"]["total_bonus"] == 1060000

    # 2. build_index infers embed_model from embedder & query_kb(..., use_dense=False) skips dense encoding
    class _FakeEmbedder:
        def __init__(self) -> None:
            self.model_name = "fake-embed"
            self.calls = 0

        def encode(self, texts: list[str]) -> np.ndarray:
            self.calls += 1
            return np.ones((len(texts), 4), dtype=np.float32)

    kb_dir = tmp_path / "kb_emb"
    kb_dir.mkdir()
    (kb_dir / "doc.md").write_text("---\nid: d1\ntitle: D1\n---\n東京 交通費 規定\n", encoding="utf-8")
    db_path = tmp_path / "emb.sqlite"
    emb = _FakeEmbedder()
    rep = kb.build_index(kb_dir, db_path, use_dense=True, embedder=emb)
    assert rep["embed_model"] == "fake-embed"
    assert emb.calls == 1

    emb.calls = 0
    r_bm25 = kb.query_kb(db_path, "交通費", use_dense=False, embedder=emb)
    assert r_bm25["hits"] and r_bm25["hits"][0]["doc_id"] == "d1"
    assert emb.calls == 0

    r_dense = kb.query_kb(db_path, "交通費", use_dense=True, embedder=emb)
    assert emb.calls == 1
    assert r_dense["hits"][0]["doc_id"] == "d1"


def test_extract_rules_priority_list_schema_grounding_and_topic_switch(tmp_path: Path) -> None:
    # 1. _build_search_query skips prior turn on explicit topic-switch marker
    _, q_follow = serve._build_search_query(
        [
            {"role": "user", "content": "リモートワークの上限は？"},
            {"role": "assistant", "content": "週4日です。"},
            {"role": "user", "content": "育児中はどうなりますか？"},
        ]
    )
    assert "リモートワーク" in q_follow and "育児中" in q_follow

    _, q_switch = serve._build_search_query(
        [
            {"role": "user", "content": "リモートワークの上限は？"},
            {"role": "assistant", "content": "週4日です。"},
            {"role": "user", "content": "ありがとう。ところでPythonでフィボナッチ関数を書いて。"},
        ]
    )
    assert q_switch == "ありがとう。ところでPythonでフィボナッチ関数を書いて。"

    # 2. _check_input_grounding treats explicit LLM default values (False/0/[]) as "default"
    g_rule = {
        "inputs": {
            "has_spouse": {"type": "bool", "default": False},
            "spouse_income": {"type": "int", "default": 0},
            "dependents": {"type": "list", "default": []},
            "salary": {"type": "int"},
        }
    }
    g = serve._check_input_grounding(
        g_rule,
        {"has_spouse": False, "spouse_income": 0, "dependents": [], "salary": 7000000},
        {"inputs": {"has_spouse": False, "spouse_income": 0, "dependents": [], "salary": 7000000}},
        "給与収入7,000,000円の所得税は？",
    )
    assert g == {"has_spouse": "default", "spouse_income": "default", "dependents": "default", "salary": "user_literal"}

    # 3. extract_and_eval_rules includes list item schema (no defaults), stops early on first ok, prioritizes status
    kb_dir = tmp_path / "kb_rules"
    _write_sample_kb(kb_dir)
    state = serve.GatewayState(kb_dir, "http://127.0.0.1:1", use_dense=False)
    calls = []

    def _fake_upstream(_path: str, payload: dict):
        calls.append(payload)
        if len(calls) == 1:
            return 200, {}, json.dumps({"choices": [{"message": {"content": '{"items": [{"age": 72}]}'}}]}).encode("utf-8")
        return 200, {}, json.dumps({"choices": [{"message": {"content": '{"x": 1}'}}]}).encode("utf-8")

    state.upstream_post_json = _fake_upstream  # type: ignore[method-assign]
    hits = [
        {
            "doc_id": "r1",
            "kind": "rule",
            "rule": {
                "id": "r1",
                "title": "R1",
                "inputs": {
                    "items": {
                        "type": "list",
                        "item": {"age": {"type": "int"}, "flag": {"type": "bool", "default": True}},
                    }
                },
                "defs": {"d": {"expr": "10 if flag else 0"}},
                "outputs": {"out": {"expr": "sum(items, d)"}},
            },
        },
        {
            "doc_id": "r2",
            "kind": "rule",
            "rule": {
                "id": "r2",
                "title": "R2",
                "inputs": {"x": {"type": "int"}},
                "defs": {},
                "outputs": {"y": {"expr": "reject('not matching')"}},
            },
        },
    ]
    res, st = state.extract_and_eval_rules([{"role": "user", "content": "72歳の家族あり"}], hits)
    assert st == "ok"
    assert len(calls) == 1  # stopped early after r1 returned ok!
    assert '"age"' in calls[0]["messages"][0]["content"]
    assert '"default"' not in calls[0]["messages"][0]["content"]
    assert res[0]["outputs"]["out"] == 10


def test_train_gate_npz_2stage_bypass_and_validation(tmp_path: Path) -> None:
    import sqlite3

    import numpy as np

    class _DummyEmb:
        model_name = "dummy-emb"

        def encode(self, texts):
            rows = []
            for t in texts:
                if "給与" in t or "支給" in t:
                    v = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
                elif "古い" in t or "廃止" in t:
                    v = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
                else:
                    v = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)
                rows.append(v)
            return np.vstack(rows)

    class _LowReranker:
        def __init__(self) -> None:
            self.calls = 0

        def score(self, pairs):
            self.calls += 1
            return [0.05] * len(pairs)

    kb_dir = tmp_path / "kb_gate"
    (kb_dir / "docs").mkdir(parents=True)
    (kb_dir / "docs" / "salary.md").write_text(
        "---\nid: salary_doc\ntitle: 給与規定\n---\n給与支給日は毎月25日です。\n",
        encoding="utf-8",
    )
    (kb_dir / "docs" / "old.md").write_text(
        "---\nid: old_policy\ntitle: 廃止規定\nvalid_until: 2024-01-01\n---\n廃止された古い規定です。\n",
        encoding="utf-8",
    )
    db_path = tmp_path / "kb.sqlite"
    emb = _DummyEmb()
    kb.build_index(kb_dir, db_path, use_dense=True, embedder=emb)

    gate_npz = tmp_path / "gate.npz"
    examples = [
        {"question": "給与支給日はいつですか？", "label": 1},
        {"question": "給与の支給について教えて", "in_domain": True},
        {"question": "明日の天気は晴れですか？", "label": 0},
        {"question": "Pythonでリストを並べ替える方法", "in_domain": False},
    ]
    gate_model, rep = kb.train_gate(db_path, examples, out_path=gate_npz, embedder=emb, threshold=0.5)
    assert gate_npz.exists()
    assert rep["use_emb"] is True
    assert rep["embed_model"] == "dummy-emb"
    assert gate_model.w.shape == (10,)

    with np.load(str(gate_npz), allow_pickle=False) as d:
        for k in ("w", "b", "mu", "sd", "meta_json"):
            assert k in d
        meta = json.loads(np.asarray(d["meta_json"], dtype=np.uint8).tobytes().decode("utf-8"))
        assert meta["format"] == kb.GATE_FORMAT_VERSION

    # Corrupt gate validation (non-positive sd)
    bad_npz = tmp_path / "bad_gate.npz"
    kb.GateModel(gate_model.w, gate_model.b, gate_model.mu, gate_model.sd).save(bad_npz)
    with np.load(str(bad_npz), allow_pickle=False) as d:
        np.savez(str(bad_npz), w=d["w"], b=d["b"], mu=d["mu"], sd=np.zeros_like(d["sd"]), meta_json=d["meta_json"])
    with pytest.raises(ValueError):
        kb.GateModel.load(bad_npz)

    rer = _LowReranker()
    # Out-of-domain query short-circuits before reranker
    res_out = kb.query_kb(db_path, "明日の天気は？", gate=gate_npz, embedder=emb, reranker=rer)
    assert res_out["band"] == "bypass"
    assert rer.calls == 0
    assert "gate_score" in res_out
    assert res_out["resolution_log"][0]["event"] == "gate_bypass"

    # Gate-passed in-domain query is NOT re-bypassed even with low reranker score (0.05 < 0.15)
    res_in = kb.query_kb(db_path, "給与支給日はいつ？", gate=gate_npz, gate_threshold=0.1, embedder=emb, reranker=rer)
    assert rer.calls == 1
    assert res_in["band"] == "soft"
    assert res_in["hits"][0]["doc_id"] == "salary_doc"
    assert "gate_score" in res_in

    # Even if gate passes (threshold=0.0), expired-only FTS/dense match still bypasses after resolve_graph
    with sqlite3.connect(str(db_path)) as c:
        c.execute("DELETE FROM documents WHERE doc_id = 'salary_doc'")
        c.execute("DELETE FROM chunks WHERE doc_id = 'salary_doc'")
        c.execute("INSERT INTO chunks_fts(chunks_fts) VALUES('rebuild')")
    res_exp = kb.query_kb(
        db_path,
        "廃止された古い規定について",
        as_of="2026-01-01",
        gate=gate_npz,
        gate_threshold=0.0,
        embedder=emb,
        reranker=rer,
    )
    assert res_exp["band"] == "bypass"
    assert res_exp["hits"] == []

    # Validation failures on mismatched embed_model or use_dense=False
    with pytest.raises(ValueError):
        kb.query_kb(db_path, "給与支給日は？", gate=gate_npz, use_dense=False)
    with pytest.raises(ValueError):
        kb.query_kb(db_path, "給与支給日は？", gate=gate_npz, embed_model="other-model", embedder=emb)

    # Class-balanced weights keep threshold=0.5 calibrated even on 10:2 imbalanced training data
    imb_examples = [{"question": f"給与支給日テスト{i}", "label": 1} for i in range(10)] + [
        {"question": "明日の天気は？", "label": 0},
        {"question": "Pythonでソートする方法", "label": 0},
    ]
    imb_npz = tmp_path / "imb_gate.npz"
    # Build fresh index containing salary_doc (deleted above) to test both out/in behavior
    kb_imb = tmp_path / "kb_imb"
    (kb_imb / "docs").mkdir(parents=True)
    (kb_imb / "docs" / "salary.md").write_text("---\nid: salary_doc\ntitle: 給与規定\n---\n給与支給日は毎月25日です。\n", encoding="utf-8")
    db_imb = tmp_path / "imb.sqlite"
    kb.build_index(kb_imb, db_imb, use_dense=True, embedder=emb)
    kb.train_gate(db_imb, imb_examples, out_path=imb_npz, embedder=emb, threshold=0.5)
    rer_imb = _LowReranker()
    res_imb_out = kb.query_kb(db_imb, "明日の天気は晴れですか？", gate=imb_npz, embedder=emb, reranker=rer_imb)
    assert res_imb_out["band"] == "bypass"
    assert rer_imb.calls == 0


def test_serve_gate_header_and_validation(tmp_path: Path) -> None:
    import numpy as np

    class _DummyEmb:
        model_name = "dummy-emb"

        def encode(self, texts):
            rows = []
            for t in texts:
                if "給与" in t or "計算" in t or "x=" in t:
                    rows.append(np.array([1.0, 0.0], dtype=np.float32))
                else:
                    rows.append(np.array([0.0, 1.0], dtype=np.float32))
            return np.vstack(rows)

    kb_dir = tmp_path / "kb_srv"
    (kb_dir / "rules").mkdir(parents=True)
    rule_a = {
        "kind": "rule",
        "id": "rule_a",
        "title": "ルールA",
        "inputs": {"x": {"type": "int"}, "flag": {"type": "bool", "default": False}},
        "outputs": {"out_a": {"expr": "x + (10 if flag else 0)"}},
    }
    rule_b = {
        "kind": "rule",
        "id": "rule_b",
        "title": "ルールB",
        "inputs": {"x": {"type": "int"}},
        "outputs": {"out_b": {"expr": "x * 2"}},
    }
    rule_c = {
        "kind": "rule",
        "id": "rule_c",
        "title": "ルールC",
        "inputs": {"x": {"type": "int"}, "flag": {"type": "bool", "default": False}, "extra": {"type": "int"}},
        "outputs": {"out_c": {"expr": "x + extra"}},
    }
    (kb_dir / "rules" / "rule_a.rule.json").write_text(json.dumps(rule_a, ensure_ascii=False), encoding="utf-8")
    (kb_dir / "rules" / "rule_b.rule.json").write_text(json.dumps(rule_b, ensure_ascii=False), encoding="utf-8")
    (kb_dir / "rules" / "rule_c.rule.json").write_text(json.dumps(rule_c, ensure_ascii=False), encoding="utf-8")

    emb = _DummyEmb()
    db_path = tmp_path / "srv.sqlite"
    kb.build_index(kb_dir, db_path, use_dense=True, embedder=emb)
    gate_npz = tmp_path / "srv_gate.npz"
    kb.train_gate(
        db_path,
        [
            {"question": "給与計算で x=100 を計算して", "label": 1},
            {"question": "給与の計算ルールを適用して", "label": 1},
            {"question": "Pythonのソート方法は？", "label": 0},
            {"question": "フィボナッチ数列を書いて", "label": 0},
        ],
        out_path=gate_npz,
        embedder=emb,
    )

    state = serve.GatewayState(kb_dir, "http://127.0.0.1:1", db_path=db_path, embed_model="dummy-emb", gate_path=gate_npz, embedder=emb)
    upstream_calls = []

    def _fake_upstream(_path: str, payload: dict):
        upstream_calls.append(payload)
        txt = payload["messages"][0]["content"]
        if "Extract input values" in txt:
            return 200, {}, json.dumps({"choices": [{"message": {"content": '{"x": 100, "flag": false}'}}]}).encode("utf-8")
        return 200, {}, json.dumps({"choices": [{"message": {"content": "回答です"}}]}).encode("utf-8")

    state.upstream_post_json = _fake_upstream  # type: ignore[method-assign]

    # 1. GatewayState validation failures for --gate with --no-dense or mismatched --embed-model
    with pytest.raises(ValueError):
        serve.GatewayState(kb_dir, "http://127.0.0.1:1", db_path=db_path, use_dense=False, gate_path=gate_npz)
    with pytest.raises(ValueError):
        serve.GatewayState(kb_dir, "http://127.0.0.1:1", db_path=db_path, embed_model="other-emb", gate_path=gate_npz, embedder=emb)

    # 2. HTTP endpoint emits x-kestrom-kb-gate on bypass
    httpd, _thr, stop_ev = serve.start_server(state, port=0)
    try:
        port = httpd.server_address[1]
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=json.dumps({"model": "kestrom-kb", "messages": [{"role": "user", "content": "Pythonのソート方法は？"}]}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            hdrs = {k.lower(): v for k, v in resp.headers.items()}
        assert hdrs["x-kestrom-kb-band"] == "bypass"
        assert "x-kestrom-kb-gate" in hdrs
        float(hdrs["x-kestrom-kb-gate"])
    finally:
        stop_ev.set()
        httpd.shutdown()
        httpd.server_close()


def test_serve_sidecar_exec_numeric_guard_stream_and_bypass(tmp_path: Path) -> None:
    import sys

    from kestrom import sidecar

    worker_py = tmp_path / "tax_worker.py"
    worker_py.write_text(
        "import json, sys\n"
        "_req = json.loads(sys.stdin.readline())\n"
        "sys.stdout.write(json.dumps({\n"
        "  'status': 'ok',\n"
        "  'headline': 'Tax Result',\n"
        "  'facts': ['Tax is 128646 JPY.'],\n"
        "  'allowed_numbers': [128646],\n"
        "  'fallback_text': 'Verified: 128646 JPY.',\n"
        "  'summarize': True,\n"
        "}) + '\\n')\n",
        encoding="utf-8",
    )

    cfg = {
        "schema": sidecar.CONFIG_SCHEMA,
        "sidecar_id": "tax-calc-sidecar",
        "command": [sys.executable, str(worker_py)],
        "protocol": "json_stdio",
        "gate": {
            "mode": "rules",
            "activate_choice": "activate",
            "rubric": {
                "rubric_id": "phase0",
                "rubric": "Activate sidecar only for explicit calculation prompts",
                "options": [
                    {"id": "activate", "desc": "Calc", "patterns": [r"計算"]},
                    {"id": "bypass", "desc": "Other", "aliases": []},
                ],
                "abstention_ids": ["bypass"],
            },
        },
        "numeric_guard": {"units": ["JPY"]},
    }
    cfg_path = tmp_path / "sidecar_srv.json"
    cfg_path.write_text(json.dumps(cfg, ensure_ascii=False), encoding="utf-8")

    # Unsupported probe/local-model configs are rejected eagerly
    bad_probe_cfg = tmp_path / "bad_probe.json"
    bad_probe_cfg.write_text(json.dumps({**cfg, "gate": {"mode": "probe", "probe_file": "p.npz", "rubric": cfg["gate"]["rubric"]}}), encoding="utf-8")
    kb_dir = tmp_path / "kb_sc"
    _write_sample_kb(kb_dir)
    with pytest.raises(ValueError):
        serve.GatewayState(kb_dir, "http://127.0.0.1:1", use_dense=False, sidecar_config=bad_probe_cfg)
    bad_dec_cfg = tmp_path / "bad_dec.json"
    bad_dec_cfg.write_text(json.dumps({**cfg, "decision": {"model": "/tmp/model"}}), encoding="utf-8")
    with pytest.raises(ValueError):
        serve.GatewayState(kb_dir, "http://127.0.0.1:1", use_dense=False, sidecar_config=bad_dec_cfg)

    state = serve.GatewayState(kb_dir, "http://127.0.0.1:1", use_dense=False, enable_calc=False, sidecar_config=cfg_path)
    upstream_reply = ["The verified tax is 128646 JPY."]

    def _fake_upstream(_path: str, payload: dict):
        content = upstream_reply[0]
        if any("リモートワーク" in str(m.get("content", "")) for m in payload.get("messages", [])):
            content = "通常社員は週4日です。"
        return 200, {}, json.dumps({"choices": [{"message": {"content": content}}]}, ensure_ascii=False).encode("utf-8")

    state.upstream_post_json = _fake_upstream  # type: ignore[method-assign]

    httpd, _thr, stop_ev = serve.start_server(state, port=0)
    try:
        port = httpd.server_address[1]
        url = f"http://127.0.0.1:{port}/v1/chat/completions"

        def _post(body: dict) -> tuple[dict[str, str], bytes]:
            req = urllib.request.Request(
                url,
                data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=10) as resp:
                return {k.lower(): v for k, v in resp.headers.items()}, resp.read()

        # 1. Non-matching prompt bypasses sidecar and runs KB path
        hdrs1, raw1 = _post({"model": "kestrom-kb", "messages": [{"role": "user", "content": "リモートワークの上限は？"}]})
        assert "x-kestrom-sidecar" not in hdrs1
        assert hdrs1["x-kestrom-kb-band"] != "sidecar"
        assert "週4日" in json.loads(raw1.decode("utf-8"))["choices"][0]["message"]["content"]

        # 2. Matching prompt + faithful summary passes numeric guard
        hdrs2, raw2 = _post({"model": "kestrom-kb", "messages": [{"role": "user", "content": "税額を計算して"}]})
        assert hdrs2["x-kestrom-kb-band"] == "sidecar"
        assert hdrs2["x-kestrom-sidecar"] == "ok"
        assert hdrs2["x-kestrom-sidecar-guard"] == "pass"
        assert json.loads(raw2.decode("utf-8"))["choices"][0]["message"]["content"] == "The verified tax is 128646 JPY."

        # 3. Matching prompt + hallucinated number triggers numeric guard fallback
        upstream_reply[0] = "Tax is 999999 JPY."
        hdrs3, raw3 = _post({"model": "kestrom-kb", "messages": [{"role": "user", "content": "税額を計算して"}]})
        assert hdrs3["x-kestrom-kb-band"] == "sidecar"
        assert hdrs3["x-kestrom-sidecar-guard"] == "fallback"
        assert json.loads(raw3.decode("utf-8"))["choices"][0]["message"]["content"] == "Verified: 128646 JPY."

        # 4. Streaming (stream=True) emits verified fallback SSE without hallucinated numbers
        hdrs4, raw4 = _post({"model": "kestrom-kb", "stream": True, "messages": [{"role": "user", "content": "税額を計算して"}]})
        sse_txt = raw4.decode("utf-8")
        assert hdrs4["content-type"].startswith("text/event-stream")
        assert hdrs4["x-kestrom-sidecar-guard"] == "fallback"
        assert "Verified: 128646 JPY." in sse_txt
        assert "999999" not in sse_txt
        assert "data: [DONE]" in sse_txt

        # 5. Streaming (stream=True) with faithful summary emits guard=pass SSE
        upstream_reply[0] = "The verified tax is 128646 JPY."
        hdrs5, raw5 = _post({"model": "kestrom-kb", "stream": True, "messages": [{"role": "user", "content": "税額を計算して"}]})
        assert hdrs5["x-kestrom-sidecar-guard"] == "pass"
        assert "The verified tax is 128646 JPY." in raw5.decode("utf-8")
    finally:
        stop_ev.set()
        httpd.shutdown()
        httpd.server_close()


def test_serve_sidecar_edge_cases_and_exceptions(tmp_path: Path) -> None:
    import sys

    from kestrom import sidecar

    kb_dir = tmp_path / "kb_edge"
    _write_sample_kb(kb_dir)

    host_state = tmp_path / "host_state.json"
    host_state.write_text('{"state_id": "hs-1", "rate": 21}', encoding="utf-8")
    skill_file = tmp_path / "skill.txt"
    skill_file.write_text("SIDECAR_SKILL_SYSTEM_RULE", encoding="utf-8")

    worker_py = tmp_path / "edge_worker.py"
    worker_py.write_text(
        "import json, sys\n"
        "req = json.loads(sys.stdin.readline())\n"
        "txt = (req.get('questions') or {}).get('input_text', '')\n"
        "if 'エラー' in txt:\n"
        "    sys.stdout.write(json.dumps({'status': 'error', 'error': 'engine refused'}) + '\\n')\n"
        "elif '要約なし' in txt:\n"
        "    sys.stdout.write(json.dumps({'status': 'ok', 'facts': ['Fixed: 500 JPY.'], 'allowed_numbers': [500], 'fallback_text': 'Fixed: 500 JPY.', 'summarize': False}) + '\\n')\n"
        "else:\n"
        "    sys.stdout.write(json.dumps({'status': 'ok', 'headline': 'H', 'facts': ['Amount is 777 JPY.'], 'allowed_numbers': [777], 'fallback_text': 'Fallback 777 JPY.', 'summarize': True}) + '\\n')\n",
        encoding="utf-8",
    )

    cfg = {
        "schema": sidecar.CONFIG_SCHEMA,
        "sidecar_id": "edge-sidecar",
        "command": [sys.executable, str(worker_py)],
        "protocol": "json_stdio",
        "host_state_file": str(host_state),
        "skill_file": str(skill_file),
        "gate": {
            "mode": "rules",
            "activate_choice": "activate",
            "rubric": {
                "rubric_id": "phase0",
                "rubric": "Activate on edge triggers",
                "options": [
                    {"id": "activate", "desc": "Sidecar", "patterns": [r"計算|エラー|要約なし|曖昧"]},
                    {"id": "bypass", "desc": "KB", "aliases": []},
                ],
                "abstention_ids": ["bypass"],
            },
        },
        "rubrics": [
            {
                "rubric_id": "op",
                "rubric": "Operation",
                "options": [
                    {"id": "run", "desc": "Run", "patterns": [r"計算|エラー|要約なし"]},
                    {"id": "clarify", "desc": "Clarify", "aliases": []},
                ],
                "abstention_ids": ["clarify"],
            }
        ],
        "numeric_guard": {"units": ["JPY"]},
    }
    cfg_path = tmp_path / "edge_cfg.json"
    cfg_path.write_text(json.dumps(cfg, ensure_ascii=False), encoding="utf-8")

    # Startup validation: backend_policy=readout_1tok and >8-option auto rubric without student_dir are rejected
    bad_pol = tmp_path / "bad_pol.json"
    bad_pol.write_text(
        json.dumps({**cfg, "rubrics": [{"rubric_id": "r", "rubric": "r", "backend_policy": "readout_1tok", "options": [{"id": "a", "desc": "a"}, {"id": "b", "desc": "b"}], "abstention_ids": ["b"]}]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        serve.GatewayState(kb_dir, "http://127.0.0.1:1", use_dense=False, sidecar_config=bad_pol)

    many_opts = [{"id": f"o{i}", "desc": f"opt {i}", "aliases": [f"a{i}"]} for i in range(9)] + [{"id": "clarify", "desc": "c", "aliases": []}]
    bad_many = tmp_path / "bad_many.json"
    bad_many.write_text(
        json.dumps({**cfg, "rubrics": [{"rubric_id": "many", "rubric": "m", "options": many_opts, "abstention_ids": ["clarify"]}]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        serve.GatewayState(kb_dir, "http://127.0.0.1:1", use_dense=False, sidecar_config=bad_many)

    state = serve.GatewayState(kb_dir, "http://127.0.0.1:1", use_dense=False, enable_calc=False, sidecar_config=cfg_path)
    seen_payloads: list[dict] = []
    mode = ["reasoning_only"]

    def _fake_upstream(_path: str, payload: dict):
        seen_payloads.append(payload)
        if any("リモートワーク" in str(m.get("content", "")) for m in payload.get("messages", [])):
            return 200, {}, json.dumps({"choices": [{"message": {"content": "週4日です"}}]}, ensure_ascii=False).encode("utf-8")
        if mode[0] == "reasoning_only":
            # Empty content + leaked reasoning_content must NOT be treated as user summary
            return 200, {}, json.dumps({"choices": [{"message": {"content": "", "reasoning_content": "777 JPY internal thought"}}]}).encode("utf-8")
        return 200, {}, json.dumps({"choices": [{"message": {"content": "Verified 777 JPY."}}]}).encode("utf-8")

    state.upstream_post_json = _fake_upstream  # type: ignore[method-assign]
    httpd, _thr, stop_ev = serve.start_server(state, port=0)
    try:
        port = httpd.server_address[1]
        url = f"http://127.0.0.1:{port}/v1/chat/completions"

        def _post(body: dict) -> tuple[int, dict[str, str], dict]:
            req = urllib.request.Request(
                url,
                data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=10) as resp:
                    return resp.status, {k.lower(): v for k, v in resp.headers.items()}, json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as e:
                return e.code, {k.lower(): v for k, v in e.headers.items()}, json.loads(e.read().decode("utf-8"))

        # 1. reasoning_content-only upstream falls back cleanly + skill_file injected as system message
        st1, h1, b1 = _post({"model": "kestrom-kb", "messages": [{"role": "user", "content": "計算して"}]})
        assert st1 == 200
        assert h1["x-kestrom-sidecar-guard"] == "fallback"
        assert b1["choices"][0]["message"]["content"] == "Fallback 777 JPY."
        assert seen_payloads[-1]["messages"][0] == {"role": "system", "content": "SIDECAR_SKILL_SYSTEM_RULE"}

        # 2. summarize=False skips upstream LLM and sets guard=none
        n_before = len(seen_payloads)
        st2, h2, b2 = _post({"model": "kestrom-kb", "messages": [{"role": "user", "content": "要約なしで"}]})
        assert st2 == 200 and len(seen_payloads) == n_before
        assert h2["x-kestrom-sidecar"] == "ok" and h2["x-kestrom-sidecar-guard"] == "none"
        assert b2["choices"][0]["message"]["content"] == "Fixed: 500 JPY."

        # 3. Phase 1 abstention -> guard=none
        st3, h3, _b3 = _post({"model": "kestrom-kb", "messages": [{"role": "user", "content": "曖昧です"}]})
        assert st3 == 200 and h3["x-kestrom-sidecar"] == "clarification_required" and h3["x-kestrom-sidecar-guard"] == "none"

        # 4. Sidecar engine error -> sidecar=error, guard=none
        st4, h4, b4 = _post({"model": "kestrom-kb", "messages": [{"role": "user", "content": "エラー確認"}]})
        assert st4 == 200 and h4["x-kestrom-sidecar"] == "error" and h4["x-kestrom-sidecar-guard"] == "none"
        assert "failed" in b4["choices"][0]["message"]["content"].lower()

        # 5. Post-activation runtime exception (deleted host_state_file) returns HTTP 502 instead of dropping connection
        host_state.unlink()
        st5, h5, b5 = _post({"model": "kestrom-kb", "messages": [{"role": "user", "content": "計算して"}]})
        assert st5 == 502 and h5["x-kestrom-sidecar"] == "error" and h5["x-kestrom-sidecar-guard"] == "none"
        assert "failed" in b5["error"].lower()

        # 6. Phase 0 activation exception falls back to normal KB path without breaking non-sidecar queries
        def _broken_activate(_entry):
            raise RuntimeError("boom in phase 0")

        state.sidecar_runner.should_activate = _broken_activate  # type: ignore[method-assign]
        st6, h6, b6 = _post({"model": "kestrom-kb", "messages": [{"role": "user", "content": "リモートワークの上限は？"}]})
        assert st6 == 200
        assert "x-kestrom-sidecar" not in h6
        assert h6["x-kestrom-kb-band"] != "sidecar"
        assert "週4日" in b6["choices"][0]["message"]["content"]
    finally:
        stop_ev.set()
        httpd.shutdown()
        httpd.server_close()


def test_serve_sidecar_concurrency_single_activate_and_large_gate_rubric(tmp_path: Path) -> None:
    import sys
    import time

    from kestrom import sidecar

    kb_dir = tmp_path / "kb_conc"
    _write_sample_kb(kb_dir)

    worker_py = tmp_path / "slow_worker.py"
    worker_py.write_text(
        "import json, sys, time\n"
        "_req = json.loads(sys.stdin.readline())\n"
        "time.sleep(0.6)\n"
        "sys.stdout.write(json.dumps({'status': 'ok', 'facts': ['Slow: 100 JPY.'], 'allowed_numbers': [100], 'fallback_text': 'Slow 100 JPY.', 'summarize': False}) + '\\n')\n",
        encoding="utf-8",
    )

    # gate.rubric with 10 options (no explicit backend_policy, no student_dir) is allowed because gate runs rules
    gate_opts = [{"id": f"g{i}", "desc": f"opt {i}", "patterns": [r"計算"] if i == 0 else [rf"pat{i}"]} for i in range(9)] + [
        {"id": "bypass", "desc": "bypass", "aliases": []}
    ]
    cfg = {
        "schema": sidecar.CONFIG_SCHEMA,
        "sidecar_id": "conc-sidecar",
        "command": [sys.executable, str(worker_py)],
        "protocol": "json_stdio",
        "gate": {
            "mode": "rules",
            "activate_choice": "g0",
            "rubric": {
                "rubric_id": "phase0_many",
                "rubric": "10-option rules gate",
                "options": gate_opts,
                "abstention_ids": ["bypass"],
            },
        },
    }
    cfg_path = tmp_path / "conc_cfg.json"
    cfg_path.write_text(json.dumps(cfg, ensure_ascii=False), encoding="utf-8")

    state = serve.GatewayState(kb_dir, "http://127.0.0.1:1", use_dense=False, enable_calc=False, sidecar_config=cfg_path)

    def _fake_upstream(_path: str, _payload: dict):
        return 200, {}, json.dumps({"choices": [{"message": {"content": "週4日です"}}]}, ensure_ascii=False).encode("utf-8")

    state.upstream_post_json = _fake_upstream  # type: ignore[method-assign]

    act_calls = 0
    orig_activate = state.sidecar_runner.should_activate

    def _counted_activate(entry):
        nonlocal act_calls
        act_calls += 1
        return orig_activate(entry)

    state.sidecar_runner.should_activate = _counted_activate  # type: ignore[method-assign]

    httpd, _thr, stop_ev = serve.start_server(state, port=0)
    try:
        port = httpd.server_address[1]
        url = f"http://127.0.0.1:{port}/v1/chat/completions"

        def _post(body: dict) -> tuple[int, dict[str, str]]:
            req = urllib.request.Request(
                url,
                data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=10) as resp:
                return resp.status, {k.lower(): v for k, v in resp.headers.items()}

        slow_res: dict[str, int] = {}

        def _run_slow() -> None:
            st, _ = _post({"model": "kestrom-kb", "messages": [{"role": "user", "content": "計算して"}]})
            slow_res["status"] = st

        t = threading.Thread(target=_run_slow)
        t.start()
        time.sleep(0.1)
        t0 = time.perf_counter()
        st_kb, h_kb = _post({"model": "kestrom-kb", "messages": [{"role": "user", "content": "リモートワークの上限は？"}]})
        kb_elapsed = time.perf_counter() - t0
        t.join(timeout=10)

        assert st_kb == 200 and h_kb["x-kestrom-kb-band"] != "sidecar"
        assert slow_res.get("status") == 200
        assert kb_elapsed < 0.45  # slow sidecar (0.6s) did NOT block concurrent KB query
        assert act_calls == 2  # exactly once for sidecar request + once for KB request (not doubled)
    finally:
        stop_ev.set()
        httpd.shutdown()
        httpd.server_close()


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
