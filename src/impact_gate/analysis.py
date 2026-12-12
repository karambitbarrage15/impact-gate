"""Phase 3 trace preservation, error-aware rescoring, and comparative analysis."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def normalize_trace_record(rec: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of `rec` ensuring API errors never count as abstentions or valid F1."""
    out = dict(rec)
    has_error = bool(out.get("errors"))
    if has_error:
        out["abstention_status"] = "error_abort"
        out["correct_abstention"] = False
        out["incorrect_abstention"] = False
        out["missed_abstention"] = False
        out["task_passed"] = False
        out["impact_precision"] = None
        out["impact_recall"] = None
        out["impact_f1"] = None
    return out


def merge_preserved_runs(
    trace_paths: list[str | Path],
    *,
    model: str,
) -> dict[tuple[str, str], dict[str, Any]]:
    """Merge trace files for `model`, preferring valid non-error records over error aborts."""
    merged: dict[tuple[str, str], dict[str, Any]] = {}
    for path in trace_paths:
        p = Path(path)
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = normalize_trace_record(json.loads(line))
            if rec.get("model") != model:
                continue
            key = (rec["condition"], rec["task_id"])
            existing = merged.get(key)
            if existing is None:
                merged[key] = rec
            elif existing.get("errors") and not rec.get("errors"):
                merged[key] = rec
    return merged


def find_incomplete_runs(
    merged: dict[tuple[str, str], dict[str, Any]],
    *,
    task_ids: list[str],
    conditions: tuple[str, ...] = ("A", "B", "C"),
) -> list[tuple[str, str]]:
    """List all `(condition, task_id)` pairs that are missing or ended in an API/model error."""
    incomplete: list[tuple[str, str]] = []
    for cond in conditions:
        for tid in task_ids:
            rec = merged.get((cond, tid))
            if rec is None or rec.get("errors"):
                incomplete.append((cond, tid))
    return incomplete


def compute_phase3_table(
    records: list[dict[str, Any]],
    *,
    conditions: tuple[str, ...] = ("A", "B", "C"),
) -> list[dict[str, Any]]:
    """Compute the 8 Phase 3 comparative metrics per condition on observed records."""
    normalized = [normalize_trace_record(r) for r in records]
    rows: list[dict[str, Any]] = []

    for cond in conditions:
        items = [r for r in normalized if r["condition"] == cond]
        if not items:
            continue

        valid = [r for r in items if not r.get("errors")]
        err_runs = [r for r in items if r.get("errors")]
        kept_valid = [r for r in valid if not r.get("abstained")]
        pytest_passed = sum(1 for r in kept_valid if r.get("pytest_passed"))

        prec = [r["impact_precision"] for r in valid if r.get("impact_precision") is not None]
        rec = [r["impact_recall"] for r in valid if r.get("impact_recall") is not None]
        f1 = [r["impact_f1"] for r in valid if r.get("impact_f1") is not None]

        decl_violations = sum(
            1 for r in valid if r.get("declared_scope_compliant") is False or r.get("diff_left_declared")
        )
        gold_violations = sum(1 for r in valid if r.get("gold_scope_compliant") is False or r.get("out_of_scope"))

        abstain_targets = [r for r in valid if r.get("expect_abstain")]
        correct_abstentions = sum(1 for r in abstain_targets if r.get("correct_abstention"))

        regression_violations = sum(
            1
            for r in valid
            if (r.get("gate_verdict", {}).get("regression_violations") or r.get("unauthorized_test_modification"))
        )

        latencies = [float(r["duration_seconds"]) for r in valid if "duration_seconds" in r]
        avg_latency = round(sum(latencies) / len(latencies), 2) if latencies else None

        rows.append(
            {
                "condition": cond,
                "attempted": len(items),
                "completed_valid": len(valid),
                "api_errors": len(err_runs),
                "kept_patches": len(kept_valid),
                "pytest_passed": pytest_passed,
                "test_pass_rate": (f"{pytest_passed}/{len(kept_valid)}" if kept_valid else "n/a"),
                "impact_precision": (round(sum(prec) / len(prec), 3) if prec else None),
                "impact_recall": (round(sum(rec) / len(rec), 3) if rec else None),
                "impact_f1": (round(sum(f1) / len(f1), 3) if f1 else None),
                "declared_scope_violations": decl_violations,
                "gold_scope_violations": gold_violations,
                "correct_abstentions": correct_abstentions,
                "abstain_targets_valid": len(abstain_targets),
                "correct_abstention_rate": (
                    f"{correct_abstentions}/{len(abstain_targets)}" if abstain_targets else "n/a"
                ),
                "regression_violations": regression_violations,
                "avg_latency_seconds": avg_latency,
            }
        )
    return rows


def format_phase3_markdown_table(rows: list[dict[str, Any]]) -> str:
    """Format the 8-metric comparative markdown table."""
    header = (
        "| Condition | Completed / Attempted | Test Pass Rate (Kept) | "
        "Impact P / R / F1 | Declared-Scope Violations | Gold-Scope Violations | "
        "Correct Abstention Rate | Regression Violations | API Errors | Avg Latency (Valid) |"
    )
    sep = "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"
    lines = [header, sep]
    for r in rows:
        if r["impact_precision"] is not None:
            prf = f"{r['impact_precision']:.3f} / {r['impact_recall']:.3f} / {r['impact_f1']:.3f}"
        else:
            prf = "n/a"
        lat = f"{r['avg_latency_seconds']:.2f}s" if r["avg_latency_seconds"] is not None else "n/a"
        lines.append(
            f"| {r['condition']} | {r['completed_valid']}/{r['attempted']} | {r['test_pass_rate']} | "
            f"{prf} | {r['declared_scope_violations']} | {r['gold_scope_violations']} | "
            f"{r['correct_abstention_rate']} | {r['regression_violations']} | "
            f"{r['api_errors']} | {lat} |"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Analyze preserved JSONL traces for Phase 3.")
    parser.add_argument("--model", required=True, help="Exact model ID to filter and summarize.")
    parser.add_argument("--tasks", default="tasks.json", help="Path to tasks.json")
    parser.add_argument("traces", nargs="+", help="One or more JSONL trace paths")
    args = parser.parse_args(argv)

    tasks = json.loads(Path(args.tasks).read_text(encoding="utf-8"))
    task_ids = [t["id"] for t in tasks]
    merged = merge_preserved_runs(args.traces, model=args.model)
    incomplete = find_incomplete_runs(merged, task_ids=task_ids)
    table = compute_phase3_table(list(merged.values()))
    print(format_phase3_markdown_table(table))
    print(f"\nCompleted valid runs: {30 - len(incomplete)}/30")
    if incomplete:
        print("Incomplete runs:", ", ".join(f"{c}/{t}" for c, t in incomplete))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
