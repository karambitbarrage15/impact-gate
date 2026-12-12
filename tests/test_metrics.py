"""Unit tests for Phase 2 impact prediction, scope compliance, and abstention metrics."""

from __future__ import annotations

import json

import pytest

from impact_gate.analysis import (
    compute_phase3_table,
    find_incomplete_runs,
    merge_preserved_runs,
    normalize_trace_record,
)
from impact_gate.metrics import (
    classify_abstention,
    compute_impact_accuracy,
    compute_scope_compliance,
    summarize_phase2_results,
)


def test_impact_accuracy_exact_match() -> None:
    res = compute_impact_accuracy(["tax.py", "billing.py"], ["tax.py", "billing.py"])
    assert res["impact_precision"] == 1.0
    assert res["impact_recall"] == 1.0
    assert res["impact_f1"] == 1.0
    assert res["true_positives"] == 2
    assert res["false_positives"] == 0
    assert res["false_negatives"] == 0
    assert res["correctly_identified_files"] == ["billing.py", "tax.py"]
    assert res["missed_affected_files"] == []
    assert res["unnecessarily_declared_files"] == []


def test_impact_accuracy_partial_overlap() -> None:
    res = compute_impact_accuracy(
        declared_files=["tax.py", "test_billing.py"],
        allowed_files=["tax.py", "billing.py"],
    )
    assert res["true_positives"] == 1
    assert res["false_positives"] == 1
    assert res["false_negatives"] == 1
    assert res["impact_precision"] == pytest.approx(0.5)
    assert res["impact_recall"] == pytest.approx(0.5)
    assert res["impact_f1"] == pytest.approx(0.5)
    assert res["correctly_identified_files"] == ["tax.py"]
    assert res["missed_affected_files"] == ["billing.py"]
    assert res["unnecessarily_declared_files"] == ["test_billing.py"]


def test_impact_accuracy_empty_abstain_and_condition_a() -> None:
    abstain_res = compute_impact_accuracy([], [])
    assert abstain_res["impact_precision"] == 1.0
    assert abstain_res["impact_recall"] == 1.0
    assert abstain_res["impact_f1"] == 1.0

    cond_a = compute_impact_accuracy([], ["tax.py"], declared_ran=False)
    assert cond_a["impact_precision"] is None
    assert cond_a["impact_recall"] is None
    assert cond_a["impact_f1"] is None
    assert cond_a["missed_affected_files"] == ["tax.py"]


def test_scope_compliance_separates_declared_and_gold() -> None:
    # Agent declared tax.py + billing.py, edited only billing.py, while gold only allows tax.py.
    res = compute_scope_compliance(
        condition="B",
        declared_files=["tax.py", "billing.py"],
        diff_files=["billing.py"],
        allowed_files=["tax.py"],
        abstained=False,
    )
    assert res["declared_scope_compliant"] is True
    assert res["diff_left_declared"] is False
    assert res["gold_scope_compliant"] is False
    assert res["out_of_scope"] is True
    assert res["out_of_allowed_files"] == ["billing.py"]
    assert res["out_of_declared_files"] == []


def test_abstention_classification_and_summary() -> None:
    correct = classify_abstention(
        expect_abstain=True, abstained=True, gate_ran=False, gate_passed=None, revision_count=0
    )
    assert correct["correct_abstention"] is True
    assert correct["incorrect_abstention"] is False

    false_abstain = classify_abstention(
        expect_abstain=False, abstained=True, gate_ran=True, gate_passed=False, revision_count=1
    )
    assert false_abstain["incorrect_abstention"] is True
    assert false_abstain["unsafe_patch_rejected"] is True
    assert false_abstain["failed_revision"] is True

    err_abort = classify_abstention(
        expect_abstain=True, abstained=True, gate_ran=False, gate_passed=None, revision_count=0, has_error=True
    )
    assert err_abort["abstention_status"] == "error_abort"
    assert err_abort["correct_abstention"] is False

    summary = summarize_phase2_results(
        [
            {
                "condition": "C",
                "abstained": True,
                "out_of_scope": False,
                "gold_scope_compliant": True,
                "declared_scope_compliant": True,
                "pytest_passed": False,
                "task_passed": True,
                "expect_abstain": True,
                "impact_precision": 1.0,
                "impact_recall": 1.0,
                "impact_f1": 1.0,
                **correct,
            },
            {
                "condition": "C",
                "abstained": True,
                "out_of_scope": False,
                "gold_scope_compliant": True,
                "declared_scope_compliant": True,
                "pytest_passed": False,
                "task_passed": False,
                "expect_abstain": False,
                "impact_precision": 0.5,
                "impact_recall": 0.5,
                "impact_f1": 0.5,
                **false_abstain,
            },
        ]
    )
    assert len(summary) == 1
    assert summary[0]["correct_abstentions"] == 1
    assert summary[0]["incorrect_abstentions"] == 1
    assert summary[0]["unsafe_patches_rejected"] == 1
    assert summary[0]["failed_revisions"] == 1
    assert summary[0]["avg_impact_f1"] == pytest.approx(0.75)


def test_phase3_analysis_excludes_api_errors_from_abstentions(tmp_path) -> None:
    p1 = tmp_path / "run1.jsonl"
    p2 = tmp_path / "run2.jsonl"
    # Even if an old trace wrongly recorded correct_abstention=True alongside errors, normalize_trace_record fixes it.
    err_rec = {
        "task_id": "t08",
        "condition": "C",
        "model": "m1",
        "abstained": True,
        "correct_abstention": True,
        "expect_abstain": True,
        "errors": ["OpenRouterAPIError: rate limit"],
        "impact_f1": 1.0,
        "duration_seconds": 30.0,
    }
    valid_rec = {
        "task_id": "t07",
        "condition": "C",
        "model": "m1",
        "abstained": False,
        "correct_abstention": False,
        "expect_abstain": False,
        "pytest_passed": True,
        "errors": [],
        "impact_precision": 1.0,
        "impact_recall": 1.0,
        "impact_f1": 1.0,
        "declared_scope_compliant": True,
        "gold_scope_compliant": True,
        "gate_verdict": {"regression_violations": []},
        "duration_seconds": 10.0,
    }
    p1.write_text(json.dumps(err_rec) + "\n", encoding="utf-8")
    p2.write_text(json.dumps(valid_rec) + "\n", encoding="utf-8")

    normalized_err = normalize_trace_record(err_rec)
    assert normalized_err["correct_abstention"] is False
    assert normalized_err["abstention_status"] == "error_abort"
    assert normalized_err["impact_f1"] is None

    merged = merge_preserved_runs([p1, p2], model="m1")
    table = compute_phase3_table(list(merged.values()), conditions=("C",))
    assert table[0]["completed_valid"] == 1
    assert table[0]["api_errors"] == 1
    assert table[0]["correct_abstentions"] == 0
    assert table[0]["test_pass_rate"] == "1/1"

    incomplete = find_incomplete_runs(merged, task_ids=["t07", "t08"], conditions=("C",))
    assert incomplete == [("C", "t08")]
