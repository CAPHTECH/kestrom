"""Deterministic, timestamp-free audits for externally trained recurrent-depth / looped models.

Three subcommands (runtime-agnostic, JSONL-based, Apache-2.0):
  - bypass:      U0 + G2 + B1 (+ B1_logit) Tier-1 T=1 bypass audit on outside and pre-event tokens
  - scaling:     Depth-by-depth +gain/-regress, negative transfer, cutoff separation, and monotonicity flags
  - speculative: U0 + S1 bit-identical self-speculative / early-exit decoding audit

All reports omit timestamps, hash every input file by SHA-256 (`report.hashed`), and reject non-finite
numbers (`allow_nan=False`) so identical inputs produce identical bytes on every run.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable

from . import report


def _is_finite_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _validate_jsonl_rows(path: str | Path, rows: list[dict[str, Any]]) -> None:
    for idx, row in enumerate(rows):
        if not isinstance(row, dict):
            raise SystemExit(f"{path}[{idx}]: row must be a JSON object")
        if "id" not in row:
            raise SystemExit(f"{path}[{idx}]: missing 'id'")
        if row.get("finish") not in ("stop", "length"):
            raise SystemExit(f"{path}[{idx}]: invalid finish {row.get('finish')!r}")
        toks = row.get("tokens")
        if not isinstance(toks, list) or not all(_is_int(t) for t in toks):
            raise SystemExit(f"{path}[{idx}]: 'tokens' must be a list of integers")


def _validate_events(path: str | Path, rows: list[dict[str, Any]]) -> None:
    for idx, row in enumerate(rows):
        ev = row.get("events")
        if not isinstance(ev, list) or not all(_is_int(e) and e >= 0 for e in ev):
            raise SystemExit(f"{path}[{idx}]: 'events' must be a list of non-negative integers")


def _load_decoder(tokenizer: str | None) -> Callable[[list[int]], str]:
    if tokenizer is None or str(tokenizer).lower() in ("none", "-"):
        return lambda xs: " ".join(str(x) for x in xs)
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(tokenizer).decode


def _max_measured(vals: list[float | None]) -> float | None:
    """The largest diff, or None when no row was checked or a checked row has no finite diff."""
    return None if not vals or None in vals else max(vals)


def _seq_with_stop(row: dict[str, Any]) -> list[int | None]:
    return list(row["tokens"]) + ([report.STOP] if row["finish"] == "stop" else [])


def _excerpt(seq: list[int | None], k: int, decode: Callable[[list[int]], str]) -> str:
    lo = max(0, k - 10)
    hi = k + 5
    return decode([x for x in seq[lo:hi] if x is not report.STOP])


def bypass(
    base1: str | Path,
    base2: str | Path,
    looped: str | Path,
    outside_ids: str | Path,
    out: str | Path,
    decode: Callable[[list[int]], str] | None = None,
) -> None:
    """Audit Tier-1 T=1 bypass of a looped model against twice-run T=1 baseline outputs (U0, G2, B1, B1_logit)."""
    dec = decode if decode is not None else (lambda xs: " ".join(str(x) for x in xs))

    raw_b1 = report.lines(base1)
    raw_b2 = report.lines(base2)
    raw_lp = report.lines(looped)
    _validate_jsonl_rows(base1, raw_b1)
    _validate_jsonl_rows(base2, raw_b2)
    _validate_jsonl_rows(looped, raw_lp)
    _validate_events(looped, raw_lp)

    data = list(report.outputs((base1, base2, looped)))
    all_ids = [i for (i, _, _), _, _ in data]
    all_id_set = set(all_ids)
    if len(all_id_set) != len(all_ids):
        raise SystemExit("duplicate prompt ids in outputs")

    out_list = report.read(outside_ids)
    if not isinstance(out_list, list) or not all(isinstance(x, str) or _is_int(x) for x in out_list):
        raise SystemExit(f"{outside_ids}: expected a JSON list of outside prompt ids (strings or integers)")
    if len(set(out_list)) != len(out_list):
        raise SystemExit(f"{outside_ids}: duplicate outside prompt ids")
    unknown = [x for x in out_list if x not in all_id_set]
    if unknown:
        raise SystemExit(f"{outside_ids}: outside ids not found in outputs: {unknown[:5]}")
    outside_set = set(out_list)

    # Determine whether logit-difference auditing is active across the looped outputs.
    logit_checks_present = any(
        ("max_abs_logit_diff" in y) or ("pre_event_max_abs_logit_diff" in y)
        for _, _, (_, _, y) in data
    )

    rows_out: list[dict[str, Any]] = []
    u0_exact = 0
    same_count = 0
    g2_exact = 0
    outside_events_empty = 0
    outside_same = 0
    outside_exact = 0
    non_firing_prompts = 0
    non_firing_exact = 0
    total_events = 0

    logit_required = 0
    logit_exact = 0
    outside_logit_exact = 0
    pre_event_required = 0
    pre_event_logit_exact = 0
    # Recorded diffs on the rows each logit check covers; None where the row has no finite value.
    checked_logit_diffs: list[float | None] = []
    pre_event_logit_diffs: list[float | None] = []

    for (qid, s, _), (_, s2, b2_row), (_, t, y) in data:
        b2_diff = b2_row.get("max_abs_logit_diff")
        if "max_abs_logit_diff" in b2_row and b2_diff is not None:
            if not _is_finite_number(b2_diff):
                raise SystemExit(f"{base2}: non-finite max_abs_logit_diff on {qid}")
            u0_ok = (s == s2) and (float(b2_diff) == 0.0)
        else:
            u0_ok = s == s2

        if u0_ok:
            u0_exact += 1

        events: list[int] = y["events"]
        total_events += len(events)
        same = s == t
        if same:
            same_count += 1
        k = report.first_difference(s, t)
        in_range = (not same) and bool(events) and k >= min(events)
        if same or in_range:
            g2_exact += 1
        if in_range:
            print(
                "FIRST DIFFERENCE IN THE RANGE",
                qid,
                k,
                repr(dec([x for x in s[k : k + 1] if x is not report.STOP])),
                "|",
                _excerpt(s, k, dec),
                "→",
                _excerpt(t, k, dec),
            )

        is_out = qid in outside_set
        ev_empty = len(events) == 0
        out_ok: bool | None = None
        if is_out:
            if ev_empty:
                outside_events_empty += 1
            if same:
                outside_same += 1
            out_ok = ev_empty and same
            if out_ok:
                outside_exact += 1

        if ev_empty:
            non_firing_prompts += 1
            if same:
                non_firing_exact += 1

        # B1_logit: strict 0.0 check on outside/non-firing rows and pre-event (min(events) > 0) rows.
        row_logit_ok: bool | None = None
        row_ld_out: float | None = None
        row_pre_out: float | None = None
        if logit_checks_present:
            raw_ld = y.get("max_abs_logit_diff")
            if raw_ld is not None and _is_finite_number(raw_ld):
                row_ld_out = float(raw_ld)
            raw_pre = y.get("pre_event_max_abs_logit_diff")
            if raw_pre is not None and _is_finite_number(raw_pre):
                row_pre_out = float(raw_pre)

            if is_out or ev_empty:
                logit_required += 1
                checked_logit_diffs.append(row_ld_out)
                row_logit_ok = row_ld_out == 0.0
                if row_logit_ok:
                    logit_exact += 1
                    if is_out:
                        outside_logit_exact += 1
            elif min(events) > 0:
                logit_required += 1
                pre_event_required += 1
                pre_event_logit_diffs.append(row_pre_out)
                row_logit_ok = row_pre_out == 0.0
                if row_logit_ok:
                    logit_exact += 1
                    pre_event_logit_exact += 1

        rows_out.append(
            {
                "id": qid,
                "is_outside": is_out,
                "original twice the same": u0_ok,
                "same": same,
                "first difference": None if same else k,
                "in the range": in_range,
                "events_count": len(events),
                "min_event": min(events) if events else None,
                "outside_exact": out_ok,
                "logit_ok": row_logit_ok,
                "max_abs_logit_diff": row_ld_out,
                "pre_event_max_abs_logit_diff": row_pre_out,
            }
        )

    totals: dict[str, Any] = {
        "prompts": len(data),
        "outside_prompts": len(out_list),
        "original twice the same": u0_exact,
        "same": same_count,
        "same or first difference in the range": g2_exact,
        "outside_events_empty": outside_events_empty,
        "outside_same": outside_same,
        "outside_exact": outside_exact,
        "non_firing_prompts": non_firing_prompts,
        "non_firing_exact": non_firing_exact,
        "events in the looped outputs": total_events,
        "logit_checks_present": logit_checks_present,
        "logit_required": logit_required,
        "logit_exact": logit_exact,
        "outside_logit_exact": outside_logit_exact,
        "pre_event_required": pre_event_required,
        "pre_event_logit_exact": pre_event_logit_exact,
        "max_logit_diff": _max_measured(checked_logit_diffs),
        "max_pre_event_logit_diff": _max_measured(pre_event_logit_diffs),
    }
    report.finish(
        out,
        {
            "generations": report.hashed((base1, base2, looped)),
            "outside_ids_file": report.hashed((outside_ids,)),
            "depth_bypass": totals,
            "depth_rows": rows_out,
        },
    )


def bypass_cli(base1, base2, looped, outside_ids, tokenizer, out):
    """CLI entrypoint for `kestrom-verify depth bypass`."""
    bypass(base1, base2, looped, outside_ids, out, decode=_load_decoder(tokenizer))


def _resolve_depth_path(spec_file: str | Path, raw_path: str) -> Path:
    p = Path(spec_file).resolve().parent / raw_path  # relative to the spec's folder; an absolute path stays as it is
    if not p.exists():
        raise SystemExit(f"{spec_file}: depth file not found: {raw_path!r}")
    return p


def _extract_iter_map(row: dict[str, Any], key: str, path: str | Path) -> dict[str, float]:
    raw = row.get(key)
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise SystemExit(f"{path}: '{key}' on {row.get('id')!r} must be a dict")
    out: dict[str, float] = {}
    for k, v in raw.items():
        if not _is_finite_number(v):
            raise SystemExit(f"{path}: non-finite value in '{key}[{k!r}]' on {row.get('id')!r}")
        out[str(k)] = float(v)
    return out


def scaling(base: str | Path, depth_spec: str | Path, scores: str | Path, out: str | Path) -> None:
    """Audit depth-by-depth +gain/-regress, negative transfer, cutoff separation, and monotonicity flags."""
    base_rows = report.lines(base)
    _validate_jsonl_rows(base, base_rows)
    base_ids = [r["id"] for r in base_rows]
    if len(set(base_ids)) != len(base_ids):
        raise SystemExit(f"{base}: duplicate prompt ids")
    base_by_id = {r["id"]: r for r in base_rows}

    spec_data = report.read(depth_spec)
    if not isinstance(spec_data, list) or not spec_data:
        raise SystemExit(f"{depth_spec}: expected a non-empty JSON list of {{label, T, path}}")
    seen_labels: set[str] = set()
    depth_entries: list[tuple[str, float, Path, list[dict[str, Any]]]] = []
    for idx, entry in enumerate(spec_data):
        if not isinstance(entry, dict):
            raise SystemExit(f"{depth_spec}[{idx}]: expected an object")
        label = entry.get("label")
        t_val = entry.get("T")
        raw_path = entry.get("path")
        if not isinstance(label, str) or not label:
            raise SystemExit(f"{depth_spec}[{idx}]: 'label' must be a non-empty string")
        if label in seen_labels:
            raise SystemExit(f"{depth_spec}: duplicate depth label {label!r}")
        seen_labels.add(label)
        prev_t = depth_entries[-1][1] if depth_entries else 1.0
        if not _is_finite_number(t_val) or float(t_val) <= prev_t:
            raise SystemExit(f"{depth_spec}[{idx}]: 'T' must be a finite number above the previous depth's T ({prev_t:g}; the base is T=1)")
        if not isinstance(raw_path, str) or not raw_path:
            raise SystemExit(f"{depth_spec}[{idx}]: 'path' must be a non-empty string")
        d_path = _resolve_depth_path(depth_spec, raw_path)
        d_rows = report.lines(d_path)
        _validate_jsonl_rows(d_path, d_rows)
        if [r["id"] for r in d_rows] != base_ids:
            raise SystemExit(f"{d_path}: prompt ids do not match {base}")
        depth_entries.append((label, float(t_val), d_path, d_rows))

    scores_raw = report.read(scores)
    if not isinstance(scores_raw, dict):
        raise SystemExit(f"{scores}: expected a JSON object")

    inline_mode = (len(scores_raw) == 0) or (scores_raw.get("source") == "inline" and len(scores_raw) == 1)

    # Resolve per-prompt cls, base_right, and by_label[label] -> bool
    scored_ids: list[str] = []
    cls_map: dict[str, str] = {}
    base_right_map: dict[str, bool] = {}
    label_right_map: dict[str, dict[str, bool]] = {lbl: {} for lbl, _, _, _ in depth_entries}

    if inline_mode:
        depth_by_id = {lbl: {r["id"]: r for r in rows} for lbl, _, _, rows in depth_entries}
        for qid in base_ids:
            br = base_by_id[qid]
            cls = str(br.get("cls", "default"))
            if cls == "outside":
                continue
            if not isinstance(br.get("right"), bool):
                raise SystemExit(f"{base}: inline scoring requires boolean 'right' on {qid!r}")
            scored_ids.append(qid)
            cls_map[qid] = cls
            base_right_map[qid] = br["right"]
            for lbl, _, d_path, _ in depth_entries:
                dr = depth_by_id[lbl][qid]
                if not isinstance(dr.get("right"), bool):
                    raise SystemExit(f"{d_path}: inline scoring requires boolean 'right' on {qid!r}")
                label_right_map[lbl][qid] = dr["right"]
    else:
        # SCORES.json keys are JSON object keys, so always strings: an integer prompt id 0 is scored under "0".
        key_ids = {str(qid) for qid in base_ids}
        if len(key_ids) != len(base_ids):
            raise SystemExit(f"{base}: prompt ids collide as SCORES.json keys (e.g. 0 and \"0\")")
        unknown_scores = [k for k in scores_raw.keys() if k not in key_ids]
        if unknown_scores:
            raise SystemExit(f"{scores}: score ids not found in {base}: {unknown_scores[:5]}")
        for qid in base_ids:
            br = base_by_id[qid]
            if str(qid) not in scores_raw:
                if br.get("cls") == "outside":
                    continue
                raise SystemExit(f"{scores}: missing score entry for prompt {qid!r}")
            sc = scores_raw[str(qid)]
            if not isinstance(sc, dict):
                raise SystemExit(f"{scores}: entry for {qid!r} must be an object")
            cls = str(sc.get("cls", br.get("cls", "default")))
            if cls == "outside" and sc.get("base_right") is None:
                continue
            if not isinstance(sc.get("base_right"), bool):
                raise SystemExit(f"{scores}: 'base_right' for {qid!r} must be boolean")
            by_lbl = sc.get("by_label")
            if not isinstance(by_lbl, dict):
                raise SystemExit(f"{scores}: 'by_label' for {qid!r} must be an object")
            scored_ids.append(qid)
            cls_map[qid] = cls
            base_right_map[qid] = sc["base_right"]
            for lbl, _, _, _ in depth_entries:
                if lbl not in by_lbl or not isinstance(by_lbl[lbl], bool):
                    raise SystemExit(f"{scores}: missing or non-bool by_label[{lbl!r}] for {qid!r}")
                label_right_map[lbl][qid] = by_lbl[lbl]

    if not scored_ids:
        raise SystemExit("no scored prompts found")

    total = len(scored_ids)
    base_right = sum(1 for qid in scored_ids if base_right_map[qid])
    base_acc = base_right / total
    base_cutoffs = sum(1 for qid in scored_ids if base_by_id[qid]["finish"] != "stop")
    base_cf_ids = [qid for qid in scored_ids if base_by_id[qid]["finish"] == "stop"]
    base_cf_total = len(base_cf_ids)
    base_cf_right = sum(1 for qid in base_cf_ids if base_right_map[qid])
    base_mean_tokens = sum(len(base_by_id[qid]["tokens"]) for qid in scored_ids) / total

    classes_sorted = sorted(set(cls_map.values()))
    base_by_class: dict[str, dict[str, Any]] = {}
    for cls in classes_sorted:
        c_ids = [qid for qid in scored_ids if cls_map[qid] == cls]
        c_right = sum(1 for qid in c_ids if base_right_map[qid])
        base_by_class[cls] = {"right": c_right, "total": len(c_ids), "acc": round(c_right / len(c_ids), 4)}

    depths_out: dict[str, dict[str, Any]] = {}
    non_monotonic_depths: list[dict[str, Any]] = []
    high_neg_transfer_depths: list[dict[str, Any]] = []
    cutoff_only_gain_depths: list[str] = []

    prev_label = "base"
    prev_T = 1.0
    prev_right = base_right
    best_label = "base"
    best_right = base_right

    for lbl, t_val, d_path, d_rows in depth_entries:
        d_by_id = {r["id"]: r for r in d_rows}
        right = 0
        gained_ids: list[str] = []
        regressed_ids: list[str] = []
        cf_right = 0
        cf_gained_ids: list[str] = []
        cf_regressed_ids: list[str] = []
        cutoff_resolved_gains: list[str] = []
        cutoffs = 0
        gen_toks = 0

        t_exec_vals: list[float] = []
        t_fired_vals: list[float] = []
        delta_accum: dict[str, list[float]] = {}
        flip_accum: dict[str, list[float]] = {}

        cls_stats: dict[str, dict[str, int]] = {
            c: {"right": 0, "total": 0, "gained": 0, "regressed": 0} for c in classes_sorted
        }

        for qid in scored_ids:
            row = d_by_id[qid]
            cls = cls_map[qid]
            b_ok = base_right_map[qid]
            d_ok = label_right_map[lbl][qid]
            b_stop = base_by_id[qid]["finish"] == "stop"

            cls_stats[cls]["total"] += 1
            if d_ok:
                right += 1
                cls_stats[cls]["right"] += 1
            if d_ok and not b_ok:
                gained_ids.append(qid)
                cls_stats[cls]["gained"] += 1
                if not b_stop and row["finish"] == "stop":
                    cutoff_resolved_gains.append(qid)
            elif b_ok and not d_ok:
                regressed_ids.append(qid)
                cls_stats[cls]["regressed"] += 1

            if b_stop:
                if d_ok:
                    cf_right += 1
                if d_ok and not b_ok:
                    cf_gained_ids.append(qid)
                elif b_ok and not d_ok:
                    cf_regressed_ids.append(qid)

            if row["finish"] != "stop":
                cutoffs += 1
            gen_toks += len(row["tokens"])

            # Optional numeric telemetry validation & aggregation
            for fld, target_list in (("mean_T_executed", t_exec_vals), ("mean_T_on_fired", t_fired_vals)):
                if fld in row and row[fld] is not None:
                    if not _is_finite_number(row[fld]):
                        raise SystemExit(f"{d_path}: non-finite '{fld}' on {qid!r}")
                    target_list.append(float(row[fld]))
            if "T_executed" in row and row["T_executed"] is not None:
                if not _is_finite_number(row["T_executed"]):
                    raise SystemExit(f"{d_path}: non-finite 'T_executed' on {qid!r}")
                if "mean_T_executed" not in row:
                    t_exec_vals.append(float(row["T_executed"]))
            for k, v in _extract_iter_map(row, "delta_by_t", d_path).items():
                delta_accum.setdefault(k, []).append(v)
            for k, v in _extract_iter_map(row, "flip_rate_by_t", d_path).items():
                flip_accum.setdefault(k, []).append(v)

        acc = right / total
        net_gain = len(gained_ids) - len(regressed_ids)
        cf_net_gain = cf_right - base_cf_right
        ntr = (len(regressed_ids) / base_right) if base_right > 0 else 0.0

        by_class_out: dict[str, dict[str, Any]] = {}
        regressed_classes: list[str] = []
        for c in classes_sorted:
            cs = cls_stats[c]
            b_c_acc = base_by_class[c]["right"] / base_by_class[c]["total"]
            c_acc = cs["right"] / cs["total"]
            by_class_out[c] = {
                "right": cs["right"],
                "total": cs["total"],
                "acc": round(c_acc, 4),
                "delta_acc_vs_base": round(c_acc - b_c_acc, 4),
                "gained": cs["gained"],
                "regressed": cs["regressed"],
            }
            if cs["regressed"] > 0:
                regressed_classes.append(c)

        entry_out: dict[str, Any] = {
            "T": int(t_val) if t_val.is_integer() else t_val,
            "right": right,
            "total": total,
            "acc": round(acc, 4),
            "delta_acc_vs_base": round(acc - base_acc, 4),
            "gained_ids": gained_ids,
            "regressed_ids": regressed_ids,
            "gained_count": len(gained_ids),
            "regressed_count": len(regressed_ids),
            "net_gain": net_gain,
            "neg_transfer_rate": round(ntr, 4),
            "by_class": by_class_out,
            "cutoff_free_total": base_cf_total,
            "cutoff_free_base_right": base_cf_right,
            "cutoff_free_right": cf_right,
            "cutoff_free_net_gain": cf_net_gain,
            "cutoff_free_gained_ids": cf_gained_ids,
            "cutoff_free_regressed_ids": cf_regressed_ids,
            "cutoff_resolved_gains": cutoff_resolved_gains,
            "cutoff_count": cutoffs,
            "cutoff_rate": round(cutoffs / total, 4),
            "mean_tokens": round(gen_toks / total, 2),
        }
        if t_exec_vals:
            entry_out["mean_T_executed"] = round(sum(t_exec_vals) / len(t_exec_vals), 4)
        if t_fired_vals:
            entry_out["mean_T_on_fired"] = round(sum(t_fired_vals) / len(t_fired_vals), 4)
        if delta_accum:
            entry_out["mean_delta_by_t"] = {
                k: round(sum(v) / len(v), 6) for k, v in sorted(delta_accum.items())
            }
        if flip_accum:
            entry_out["mean_flip_rate_by_t"] = {
                k: round(sum(v) / len(v), 6) for k, v in sorted(flip_accum.items())
            }

        depths_out[lbl] = entry_out

        if right < prev_right:
            non_monotonic_depths.append(
                {
                    "label": lbl,
                    "T": entry_out["T"],
                    "right": right,
                    "prev_label": prev_label,
                    "prev_T": int(prev_T) if float(prev_T).is_integer() else prev_T,
                    "prev_right": prev_right,
                    "drop": prev_right - right,
                }
            )
        if ntr > 0.0 and len(regressed_ids) >= 1:
            high_neg_transfer_depths.append(
                {
                    "label": lbl,
                    "T": entry_out["T"],
                    "neg_transfer_rate": round(ntr, 4),
                    "regressed_count": len(regressed_ids),
                    "regressed_classes": regressed_classes,
                }
            )
        if net_gain > 0 and cf_net_gain <= 0:
            cutoff_only_gain_depths.append(lbl)

        if right > best_right:
            best_right = right
            best_label = lbl
        prev_label = lbl
        prev_T = t_val
        prev_right = right

        print(
            f"depth_scaling [{lbl} T={entry_out['T']}]: {right}/{total} "
            f"(+{len(gained_ids)}/-{len(regressed_ids)} net={net_gain:+d}, "
            f"cf_net={cf_net_gain:+d}, ntr={ntr:.4f}, cutoffs={cutoffs})",
            flush=True,
        )

    all_input_files = [base, depth_spec, scores] + [p for _, _, p, _ in depth_entries]
    report.finish(
        out,
        {
            "inputs": report.hashed(all_input_files),
            "depth_scaling": {
                "total": total,
                "base_right": base_right,
                "base_acc": round(base_acc, 4),
                "base_cutoff_count": base_cutoffs,
                "base_cutoff_rate": round(base_cutoffs / total, 4),
                "base_cutoff_free_total": base_cf_total,
                "base_cutoff_free_right": base_cf_right,
                "base_mean_tokens": round(base_mean_tokens, 2),
                "base_by_class": base_by_class,
                "best_label": best_label,
                "best_right": best_right,
                "depths": depths_out,
            },
            "monotonicity_flags": {
                "non_monotonic_depths": non_monotonic_depths,
                "high_neg_transfer_depths": high_neg_transfer_depths,
                "cutoff_only_gain_depths": cutoff_only_gain_depths,
            },
        },
    )


def speculative(
    full1: str | Path,
    full2: str | Path,
    spec: str | Path,
    out: str | Path,
    decode: Callable[[list[int]], str] | None = None,
) -> None:
    """Audit bit-identical self-speculative / early-exit decoding against twice-run full-depth greedy outputs (U0, S1)."""
    dec = decode if decode is not None else (lambda xs: " ".join(str(x) for x in xs))

    raw_f1 = report.lines(full1)
    raw_f2 = report.lines(full2)
    raw_sp = report.lines(spec)
    _validate_jsonl_rows(full1, raw_f1)
    _validate_jsonl_rows(full2, raw_f2)
    _validate_jsonl_rows(spec, raw_sp)

    data = list(report.outputs((full1, full2, spec)))
    all_ids = [i for (i, _, _), _, _ in data]
    if len(set(all_ids)) != len(all_ids):
        raise SystemExit("duplicate prompt ids in outputs")

    rows_out: list[dict[str, Any]] = []
    u0_exact = 0
    s1_exact = 0
    acc_rates: list[float] = []
    count_rows = 0
    accepted_sum = 0
    draft_sum = 0
    full_sec_sum = 0.0
    spec_sec_sum = 0.0
    timing_complete = True

    for (qid, s, f1_row), (_, s2, _), (_, t, sp_row) in data:
        u0_ok = s == s2
        s1_ok = s == t
        if u0_ok:
            u0_exact += 1
        if s1_ok:
            s1_exact += 1

        k = None if s1_ok else report.first_difference(s, t)
        if k is not None:
            print("SPECULATIVE MISMATCH", qid, k, "|", _excerpt(s, k, dec), "≠", _excerpt(t, k, dec))

        if "acceptance_rate" in sp_row and sp_row["acceptance_rate"] is not None:
            rate = sp_row["acceptance_rate"]
            if not (_is_finite_number(rate) and 0 <= rate <= 1):
                raise SystemExit(f"{spec}: acceptance_rate on {qid!r} must be a number in [0, 1]")
            acc_rates.append(float(rate))
        elif "accepted_tokens" in sp_row and "draft_tokens" in sp_row:
            a_tok, d_tok = sp_row["accepted_tokens"], sp_row["draft_tokens"]
            if not (_is_int(a_tok) and _is_int(d_tok) and 0 <= a_tok <= d_tok):
                raise SystemExit(f"{spec}: accepted_tokens/draft_tokens on {qid!r} must be integers with 0 <= accepted <= draft")
            count_rows += 1
            accepted_sum += a_tok
            draft_sum += d_tok

        if "elapsed_sec" in f1_row and "elapsed_sec" in sp_row:
            f_sec, sp_sec = f1_row["elapsed_sec"], sp_row["elapsed_sec"]
            if not (_is_finite_number(f_sec) and _is_finite_number(sp_sec)) or float(f_sec) < 0 or float(sp_sec) < 0:
                raise SystemExit(f"invalid elapsed_sec on {qid!r}")
            full_sec_sum += float(f_sec)
            spec_sec_sum += float(sp_sec)
        else:
            timing_complete = False

        rows_out.append(
            {
                "id": qid,
                "full twice the same": u0_ok,
                "speculative exact": s1_ok,
                "first difference": k,
            }
        )

    if acc_rates and count_rows:
        raise SystemExit(f"{spec}: rows mix acceptance_rate with accepted_tokens/draft_tokens")
    mean_acc: float | None = None
    if acc_rates:
        mean_acc = round(sum(acc_rates) / len(acc_rates), 4)
    elif draft_sum > 0:
        mean_acc = round(accepted_sum / draft_sum, 4)

    speedup: float | None = None
    if timing_complete and spec_sec_sum > 0.0:
        speedup = round(full_sec_sum / spec_sec_sum, 4)

    totals: dict[str, Any] = {
        "prompts": len(data),
        "full twice the same": u0_exact,
        "speculative exact": s1_exact,
        "mismatches": len(data) - s1_exact,
        "mean_acceptance_rate": mean_acc,
        "speedup_vs_full": speedup,
    }
    report.finish(
        out,
        {
            "generations": report.hashed((full1, full2, spec)),
            "depth_speculative": totals,
            "depth_rows": rows_out,
        },
    )


def speculative_cli(full1, full2, spec, tokenizer, out):
    """CLI entrypoint for `kestrom-verify depth speculative`."""
    speculative(full1, full2, spec, out, decode=_load_decoder(tokenizer))
