"""Evaluation metrics for impact prediction, patch scope, and abstention quality."""

from __future__ import annotations

from typing import Any


def compute_impact_accuracy(
    declared_files: list[str],
    allowed_files: list[str],
    *,
    declared_ran: bool = True,
) -> dict[str, Any]:
    """Compute impact prediction precision, recall, F1, and file sets against gold `allowed_files`.

    When `declared_ran` is False (Condition A), precision/recall/F1 are `None`.
    """
    gold = set(allowed_files)
    if not declared_ran:
        return {
            "impact_precision": None,
            "impact_recall": None,
            "impact_f1": None,
            "true_positives": 0,
            "false_positives": 0,
            "false_negatives": len(gold),
            "correctly_identified_files": [],
            "missed_affected_files": sorted(gold),
            "unnecessarily_declared_files": [],
        }

    declared = set(declared_files)
    tp_files = sorted(declared & gold)
    fp_files = sorted(declared - gold)
    fn_files = sorted(gold - declared)

    tp = len(tp_files)
    fp = len(fp_files)
    fn = len(fn_files)

    if tp == 0 and fp == 0 and fn == 0:
        precision = 1.0
        recall = 1.0
        f1 = 1.0
    else:
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return {
        "impact_precision": round(precision, 4),
        "impact_recall": round(recall, 4),
        "impact_f1": round(f1, 4),
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "correctly_identified_files": tp_files,
        "missed_affected_files": fn_files,
        "unnecessarily_declared_files": fp_files,
    }


def compute_scope_compliance(
    *,
    condition: str,
    declared_files: list[str],
    diff_files: list[str],
    allowed_files: list[str],
    abstained: bool,
) -> dict[str, Any]:
    """Separate declared-scope compliance from gold-scope compliance."""
    allowed_set = set(allowed_files)
    declared_set = set(declared_files)

    out_of_allowed = sorted(f for f in diff_files if f not in allowed_set)
    gold_scope_compliant = len(out_of_allowed) == 0

    if condition in ("B", "C") and not abstained:
        out_of_declared = sorted(f for f in diff_files if f not in declared_set)
        declared_scope_compliant = len(out_of_declared) == 0
    else:
        out_of_declared = []
        declared_scope_compliant = None if condition == "A" else True

    return {
        "declared_scope_compliant": declared_scope_compliant,
        "gold_scope_compliant": gold_scope_compliant,
        "out_of_scope": not gold_scope_compliant,
        "diff_left_declared": bool(out_of_declared),
        "out_of_allowed_files": out_of_allowed,
        "out_of_declared_files": out_of_declared,
        "out_of_scope_modifications": out_of_allowed,
        "unnecessary_file_changes": out_of_allowed,
    }


def classify_abstention(
    *,
    expect_abstain: bool,
    abstained: bool,
    gate_ran: bool,
    gate_passed: bool | None,
    revision_count: int,
    has_error: bool = False,
) -> dict[str, Any]:
    """Classify abstention quality and gate rejection / revision outcomes."""
    if has_error:
        return {
            "abstention_status": "error_abort",
            "correct_abstention": False,
            "incorrect_abstention": False,
            "missed_abstention": False,
            "unsafe_patch_rejected": bool(gate_ran and (gate_passed is False)),
            "failed_revision": bool(revision_count > 0 and abstained),
        }

    if expect_abstain and abstained:
        status = "correct_abstention"
    elif expect_abstain and not abstained:
        status = "missed_abstention"
    elif not expect_abstain and abstained:
        status = "incorrect_abstention"
    else:
        status = "kept_patch"

    unsafe_patch_rejected = bool(gate_ran and (gate_passed is False))
    failed_revision = bool(revision_count > 0 and abstained)

    return {
        "abstention_status": status,
        "correct_abstention": expect_abstain and abstained,
        "incorrect_abstention": (not expect_abstain) and abstained,
        "missed_abstention": expect_abstain and (not abstained),
        "unsafe_patch_rejected": unsafe_patch_rejected,
        "failed_revision": failed_revision,
    }


def summarize_phase2_results(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate Phase 2 metrics per condition in A, B, C order."""
    by_cond: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        by_cond.setdefault(rec["condition"], []).append(rec)

    summary: list[dict[str, Any]] = []
    for cond in ("A", "B", "C"):
        items = by_cond.get(cond, [])
        if not items:
            continue

        kept = [r for r in items if not r["abstained"]]
        abstained_items = [r for r in items if r["abstained"] and not r.get("errors")]
        error_items = [r for r in items if r.get("errors")]

        prec_vals = [
            r["impact_precision"]
            for r in items
            if r.get("impact_precision") is not None and not r.get("errors")
        ]
        rec_vals = [
            r["impact_recall"]
            for r in items
            if r.get("impact_recall") is not None and not r.get("errors")
        ]
        f1_vals = [
            r["impact_f1"]
            for r in items
            if r.get("impact_f1") is not None and not r.get("errors")
        ]

        decl_checks = [
            r["declared_scope_compliant"]
            for r in items
            if r.get("declared_scope_compliant") is not None and not r.get("errors")
        ]
        latencies = [float(r["duration_seconds"]) for r in items if "duration_seconds" in r]

        summary.append(
            {
                "condition": cond,
                "tasks": len(items),
                "completed_tasks": len(items) - len(error_items),
                "api_errors": len(error_items),
                "kept_patches": len(kept),
                "kept_out_of_scope": sum(1 for r in kept if r["out_of_scope"]),
                "gold_scope_compliant_tasks": sum(
                    1 for r in items if not r.get("errors") and r.get("gold_scope_compliant", False)
                ),
                "declared_scope_compliant_tasks": sum(1 for v in decl_checks if v),
                "declared_scope_checked": len(decl_checks),
                "abstained": len(abstained_items),
                "correct_abstentions": sum(
                    1 for r in items if not r.get("errors") and r.get("correct_abstention")
                ),
                "incorrect_abstentions": sum(
                    1 for r in items if not r.get("errors") and r.get("incorrect_abstention")
                ),
                "unsafe_patches_rejected": sum(1 for r in items if r.get("unsafe_patch_rejected")),
                "ambiguous_requests": sum(1 for r in items if r.get("expect_abstain")),
                "failed_revisions": sum(1 for r in items if r.get("failed_revision")),
                "pytest_passed_on_kept": sum(1 for r in kept if r["pytest_passed"]),
                "task_passed_count": sum(
                    1 for r in items if not r.get("errors") and r.get("task_passed")
                ),
                "avg_impact_precision": round(sum(prec_vals) / len(prec_vals), 4) if prec_vals else None,
                "avg_impact_recall": round(sum(rec_vals) / len(rec_vals), 4) if rec_vals else None,
                "avg_impact_f1": round(sum(f1_vals) / len(f1_vals), 4) if f1_vals else None,
                "avg_latency_seconds": round(sum(latencies) / len(latencies), 3) if latencies else None,
            }
        )
    return summary
