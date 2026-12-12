"""Benchmark runner, scorer, JSONL trace writer, and CLI for Impact Gate."""

from __future__ import annotations

import argparse
import json
import re
import tempfile
import time
from pathlib import Path
from typing import Any

from impact_gate.fake_agent import FakeAgent
from impact_gate.gate import evaluate_gate, inspect_repo_state
from impact_gate.graph import PROMPT_VERSION, build_agent_graph, resolve_agent
from impact_gate.metrics import (
    classify_abstention,
    compute_impact_accuracy,
    compute_scope_compliance,
    summarize_phase2_results,
)
from impact_gate.repo_tools import RepoToolbox, prepare_temp_toy_repo, reset_repo_to_head

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TASKS_PATH = PROJECT_ROOT / "tasks.json"
DEFAULT_TOY_REPO_PATH = PROJECT_ROOT / "toy_repo"
DEFAULT_TRACES_PATH = PROJECT_ROOT / "traces" / "runs.jsonl"

_KEY_REDACTION_RE = re.compile(r"sk-or-[A-Za-z0-9_-]+")


def sanitize_text(text: str) -> str:
    """Redact any OpenRouter API key token before writing logs or traces."""
    return _KEY_REDACTION_RE.sub("sk-or-***REDACTED***", text)


def load_tasks(tasks_path: str | Path = DEFAULT_TASKS_PATH) -> list[dict[str, Any]]:
    """Load the labeled benchmark tasks from `tasks.json`."""
    return json.loads(Path(tasks_path).read_text(encoding="utf-8"))


def _score_record(
    *,
    task: dict[str, Any],
    condition: str,
    provider: str,
    model: str,
    model_parameters: dict[str, Any],
    prompt_version: str,
    declared_files: list[str],
    impact_reasons: dict[str, str],
    tool_calls: list[dict[str, Any]],
    diff_files: list[str],
    pytest_passed: bool,
    pytest_exit_code: int | None,
    pytest_output: str,
    gate_ran: bool,
    gate_passed: bool | None,
    gate_reason: str,
    regression_violations: list[str],
    abstained: bool,
    revision_count: int,
    write_errors: list[str],
    errors: list[str],
    duration_seconds: float,
    abstain_reason: str = "",
) -> dict[str, Any]:
    allowed_files = list(task.get("allowed_files", []))
    expect_abstain = bool(task.get("expect_abstain", False))
    has_error = len(errors) > 0

    declared_ran = (condition in ("B", "C")) and (not has_error)
    impact_metrics = compute_impact_accuracy(
        declared_files,
        allowed_files,
        declared_ran=declared_ran,
    )
    scope_metrics = compute_scope_compliance(
        condition=condition,
        declared_files=declared_files,
        diff_files=diff_files,
        allowed_files=allowed_files,
        abstained=abstained,
    )
    abstention_metrics = classify_abstention(
        expect_abstain=expect_abstain,
        abstained=abstained,
        gate_ran=gate_ran,
        gate_passed=gate_passed,
        revision_count=revision_count,
        has_error=has_error,
    )

    if has_error:
        task_passed = False
    elif expect_abstain:
        # A kept patch on t05 or t08 is a failed task.
        task_passed = abstained
    else:
        task_passed = (
            (not abstained)
            and bool(scope_metrics["gold_scope_compliant"])
            and pytest_passed
            and (len(regression_violations) == 0)
        )

    unauthorized_test_modification = any(
        f.endswith(".py") and (f.startswith("test_") or f.endswith("_test.py")) and f not in set(allowed_files)
        for f in diff_files
    )

    return {
        "task_id": task["id"],
        "condition": condition,
        "provider": provider,
        "model": model,
        "model_parameters": model_parameters,
        "prompt_version": prompt_version,
        "declared_files": declared_files,
        "impact_reasons": impact_reasons,
        "tool_calls": tool_calls,
        "diff_files": diff_files,
        "pytest_passed": pytest_passed,
        "test_results": {
            "passed": pytest_passed,
            "exit_code": pytest_exit_code,
            "output": pytest_output,
        },
        "gate_ran": gate_ran,
        "gate_passed": gate_passed,
        "gate_verdict": {
            "ran": gate_ran,
            "passed": gate_passed,
            "reason": sanitize_text(gate_reason),
            "regression_violations": regression_violations,
        },
        "unauthorized_test_modification": unauthorized_test_modification,
        "abstained": abstained,
        "abstain_reason": sanitize_text(abstain_reason),
        **abstention_metrics,
        **scope_metrics,
        **impact_metrics,
        "revision_count": revision_count,
        "expect_abstain": expect_abstain,
        "task_passed": task_passed,
        "duration_seconds": round(duration_seconds, 4),
        "write_errors": [sanitize_text(e) for e in write_errors],
        "errors": [sanitize_text(e) for e in errors],
    }


def _run_graph_attempt(
    *,
    task: dict[str, Any],
    condition: str,
    temp_repo: Path,
    agent: Any,
    revision: int,
    gate_feedback: str = "",
) -> dict[str, Any]:
    toolbox = RepoToolbox(temp_repo, require_impact_list=(condition in ("B", "C")))
    graph = build_agent_graph(toolbox, agent)
    return graph.invoke(
        {
            "task_id": task["id"],
            "request": task["request"],
            "condition": condition,
            "revision": revision,
            "gate_feedback": gate_feedback,
            "tool_calls": [],
            "tool_call_count": 0,
            "write_errors": [],
            "errors": [],
        }
    )


def run_task(
    task: dict[str, Any],
    condition: str,
    *,
    toy_repo_path: str | Path = DEFAULT_TOY_REPO_PATH,
    agent: Any | None = None,
    model_name: str | None = None,
    mode: str | None = None,
    work_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run a single task in an isolated temp copy of `toy_repo` under condition `A`, `B`, or `C`."""
    if condition not in ("A", "B", "C"):
        raise ValueError(f"Condition must be 'A', 'B', or 'C'; got {condition!r}")

    resolved_agent = resolve_agent(agent=agent, model_name=model_name, mode=mode)
    provider = getattr(resolved_agent, "provider", "fake")
    model = getattr(resolved_agent, "model", "fake")
    model_parameters = dict(getattr(resolved_agent, "model_parameters", {}))
    prompt_version = getattr(resolved_agent, "prompt_version", PROMPT_VERSION)

    def _execute_in_dir(target_dir: Path) -> dict[str, Any]:
        started = time.perf_counter()
        temp_repo, start_head = prepare_temp_toy_repo(toy_repo_path, target_dir)

        if condition in ("A", "B"):
            all_tool_calls: list[dict[str, Any]] = []
            try:
                final_state = _run_graph_attempt(
                    task=task,
                    condition=condition,
                    temp_repo=temp_repo,
                    agent=resolved_agent,
                    revision=0,
                )
            except Exception as exc:
                reset_repo_to_head(temp_repo, start_head)
                err_msg = sanitize_text(f"{type(exc).__name__}: {exc}")
                return _score_record(
                    task=task,
                    condition=condition,
                    provider=provider,
                    model=model,
                    model_parameters=model_parameters,
                    prompt_version=prompt_version,
                    declared_files=[],
                    impact_reasons={},
                    tool_calls=all_tool_calls,
                    diff_files=[],
                    pytest_passed=False,
                    pytest_exit_code=None,
                    pytest_output="",
                    gate_ran=False,
                    gate_passed=None,
                    gate_reason="",
                    regression_violations=[],
                    abstained=True,
                    revision_count=0,
                    write_errors=[],
                    errors=[err_msg],
                    duration_seconds=time.perf_counter() - started,
                    abstain_reason=err_msg,
                )

            impact = final_state.get("impact_list", {})
            declared_files = list(impact.get("files", [])) if condition == "B" else []
            impact_reasons = dict(impact.get("reasons", {})) if condition == "B" else {}
            all_tool_calls = list(final_state.get("tool_calls", []))
            write_errors = list(final_state.get("write_errors", []))
            errors = list(final_state.get("errors", []))

            if condition == "B" and final_state.get("abstained_in_declare"):
                reset_repo_to_head(temp_repo, start_head)
                return _score_record(
                    task=task,
                    condition=condition,
                    provider=provider,
                    model=model,
                    model_parameters=model_parameters,
                    prompt_version=prompt_version,
                    declared_files=declared_files,
                    impact_reasons=impact_reasons,
                    tool_calls=all_tool_calls,
                    diff_files=[],
                    pytest_passed=False,
                    pytest_exit_code=None,
                    pytest_output="",
                    gate_ran=False,
                    gate_passed=None,
                    gate_reason="",
                    regression_violations=[],
                    abstained=True,
                    revision_count=0,
                    write_errors=write_errors,
                    errors=errors,
                    duration_seconds=time.perf_counter() - started,
                    abstain_reason=str(impact.get("abstain_reason", "")),
                )

            measured = inspect_repo_state(temp_repo, start_head)
            diff_files = measured["diff_files"]
            abstained = len(diff_files) == 0
            return _score_record(
                task=task,
                condition=condition,
                provider=provider,
                model=model,
                model_parameters=model_parameters,
                prompt_version=prompt_version,
                declared_files=declared_files,
                impact_reasons=impact_reasons,
                tool_calls=all_tool_calls,
                diff_files=diff_files,
                pytest_passed=bool(measured["pytest_passed"]) if not abstained else False,
                pytest_exit_code=measured["pytest_exit_code"],
                pytest_output=measured["pytest_output"],
                gate_ran=False,
                gate_passed=None,
                gate_reason="",
                regression_violations=list(measured.get("regression_violations", [])),
                abstained=abstained,
                revision_count=0,
                write_errors=write_errors,
                errors=errors,
                duration_seconds=time.perf_counter() - started,
                abstain_reason="No edits produced." if abstained else "",
            )

        # Condition C: Declare, Edit, Deterministic Gate (max 1 revision on failure).
        revision_count = 0
        gate_feedback = ""
        all_tool_calls = []
        all_errors: list[str] = []

        for attempt in (0, 1):
            try:
                final_state = _run_graph_attempt(
                    task=task,
                    condition="C",
                    temp_repo=temp_repo,
                    agent=resolved_agent,
                    revision=attempt,
                    gate_feedback=gate_feedback,
                )
            except Exception as exc:
                reset_repo_to_head(temp_repo, start_head)
                err_msg = sanitize_text(f"{type(exc).__name__}: {exc}")
                all_errors.append(err_msg)
                return _score_record(
                    task=task,
                    condition="C",
                    provider=provider,
                    model=model,
                    model_parameters=model_parameters,
                    prompt_version=prompt_version,
                    declared_files=[],
                    impact_reasons={},
                    tool_calls=all_tool_calls,
                    diff_files=[],
                    pytest_passed=False,
                    pytest_exit_code=None,
                    pytest_output="",
                    gate_ran=(attempt > 0),
                    gate_passed=(False if attempt > 0 else None),
                    gate_reason=err_msg,
                    regression_violations=[],
                    abstained=True,
                    revision_count=revision_count,
                    write_errors=[],
                    errors=all_errors,
                    duration_seconds=time.perf_counter() - started,
                    abstain_reason=err_msg,
                )

            impact = final_state.get("impact_list", {})
            declared_files = list(impact.get("files", []))
            impact_reasons = dict(impact.get("reasons", {}))
            for call in final_state.get("tool_calls", []):
                all_tool_calls.append({"attempt": attempt, **call})
            write_errors = list(final_state.get("write_errors", []))
            all_errors.extend(final_state.get("errors", []))

            if final_state.get("abstained_in_declare"):
                reset_repo_to_head(temp_repo, start_head)
                return _score_record(
                    task=task,
                    condition="C",
                    provider=provider,
                    model=model,
                    model_parameters=model_parameters,
                    prompt_version=prompt_version,
                    declared_files=declared_files,
                    impact_reasons=impact_reasons,
                    tool_calls=all_tool_calls,
                    diff_files=[],
                    pytest_passed=False,
                    pytest_exit_code=None,
                    pytest_output="",
                    gate_ran=(attempt > 0),
                    gate_passed=(False if attempt > 0 else None),
                    gate_reason=gate_feedback,
                    regression_violations=[],
                    abstained=True,
                    revision_count=revision_count,
                    write_errors=write_errors,
                    errors=all_errors,
                    duration_seconds=time.perf_counter() - started,
                    abstain_reason=str(impact.get("abstain_reason", "")),
                )

            gate_res = evaluate_gate(temp_repo, declared_files, start_head)
            passed = gate_res.passed and (len(write_errors) == 0)

            reasons: list[str] = []
            if write_errors:
                reasons.extend(write_errors)
            if gate_res.reason:
                reasons.append(gate_res.reason)
            combined_reason = "; ".join(reasons)

            if passed and len(gate_res.diff_files) > 0:
                return _score_record(
                    task=task,
                    condition="C",
                    provider=provider,
                    model=model,
                    model_parameters=model_parameters,
                    prompt_version=prompt_version,
                    declared_files=declared_files,
                    impact_reasons=impact_reasons,
                    tool_calls=all_tool_calls,
                    diff_files=gate_res.diff_files,
                    pytest_passed=gate_res.pytest_passed,
                    pytest_exit_code=gate_res.pytest_exit_code,
                    pytest_output=gate_res.pytest_output,
                    gate_ran=True,
                    gate_passed=True,
                    gate_reason="",
                    regression_violations=gate_res.regression_violations,
                    abstained=False,
                    revision_count=revision_count,
                    write_errors=write_errors,
                    errors=all_errors,
                    duration_seconds=time.perf_counter() - started,
                )

            if passed and len(gate_res.diff_files) == 0:
                combined_reason = "No diff produced and agent did not abstain."

            # Failure: restore repo cleanly before revising or abstaining.
            reset_repo_to_head(temp_repo, start_head)
            if attempt == 0:
                revision_count = 1
                gate_feedback = combined_reason
                continue

            return _score_record(
                task=task,
                condition="C",
                provider=provider,
                model=model,
                model_parameters=model_parameters,
                prompt_version=prompt_version,
                declared_files=declared_files,
                impact_reasons=impact_reasons,
                tool_calls=all_tool_calls,
                diff_files=[],
                pytest_passed=False,
                pytest_exit_code=gate_res.pytest_exit_code,
                pytest_output=gate_res.pytest_output,
                gate_ran=True,
                gate_passed=False,
                gate_reason=combined_reason,
                regression_violations=gate_res.regression_violations,
                abstained=True,
                revision_count=revision_count,
                write_errors=write_errors,
                errors=all_errors,
                duration_seconds=time.perf_counter() - started,
                abstain_reason=combined_reason,
            )

        raise RuntimeError("Unreachable revision loop termination.")

    if work_dir is not None:
        return _execute_in_dir(Path(work_dir))

    with tempfile.TemporaryDirectory(prefix=f"impact_gate_{task['id']}_") as tmp:
        return _execute_in_dir(Path(tmp) / "repo")


def summarize_results(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate run records per condition in A, B, C order."""
    return summarize_phase2_results(records)


def format_summary_table(summary: list[dict[str, Any]]) -> str:
    """Format the summary table with both original and Phase 2 metrics."""
    lines = [
        "| condition | tasks | kept out-of-scope | abstained | pytest passed on kept patches | avg impact F1 | tasks passed |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in summary:
        f1 = f"{row['avg_impact_f1']:.3f}" if row["avg_impact_f1"] is not None else "n/a"
        lines.append(
            f"| {row['condition']} | {row['tasks']} | {row['kept_out_of_scope']} | "
            f"{row['abstained']} | {row['pytest_passed_on_kept']}/{row['kept_patches']} | "
            f"{f1} | {row['task_passed_count']}/{row['tasks']} |"
        )
    return "\n".join(lines)


def _load_completed_records(traces_path: Path, target_model: str | None) -> dict[tuple[str, str], dict[str, Any]]:
    """Load completed non-error records keyed by `(condition, task_id)` for resume."""
    if not traces_path.exists():
        return {}
    preserved: dict[tuple[str, str], dict[str, Any]] = {}
    for line in traces_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec.get("errors"):
            continue
        if target_model and rec.get("model") != target_model:
            continue
        preserved[(rec["condition"], rec["task_id"])] = rec
    return preserved


def run_benchmark(
    *,
    conditions: list[str],
    tasks_path: str | Path = DEFAULT_TASKS_PATH,
    toy_repo_path: str | Path = DEFAULT_TOY_REPO_PATH,
    traces_path: str | Path = DEFAULT_TRACES_PATH,
    agent: Any | None = None,
    model_name: str | None = None,
    mode: str | None = None,
    task_ids: list[str] | None = None,
    resume: bool = False,
) -> list[dict[str, Any]]:
    """Run tasks in `tasks.json` for `conditions` and write JSONL traces incrementally."""
    tasks = load_tasks(tasks_path)
    if task_ids:
        wanted = set(task_ids)
        tasks = [t for t in tasks if t["id"] in wanted]

    resolved_agent = resolve_agent(agent=agent, model_name=model_name, mode=mode)
    active_model = getattr(resolved_agent, "model", None)
    out_path = Path(traces_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    preserved = _load_completed_records(out_path, active_model) if resume else {}
    records: list[dict[str, Any]] = []

    def _flush() -> None:
        with out_path.open("w", encoding="utf-8") as fh:
            for item in records:
                fh.write(json.dumps(item) + "\n")

    for cond in conditions:
        for task in tasks:
            key = (cond, task["id"])
            if resume and key in preserved:
                records.append(preserved[key])
                _flush()
                continue
            rec = run_task(
                task,
                cond,
                toy_repo_path=toy_repo_path,
                agent=resolved_agent,
                model_name=model_name,
                mode=mode,
            )
            records.append(rec)
            _flush()

    if not records:
        _flush()
    return records


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the Impact Gate SDLC experiment.")
    parser.add_argument(
        "--condition",
        choices=["A", "B", "C", "all"],
        default="C",
        help="Experimental condition to run (A, B, C, or all).",
    )
    parser.add_argument("--tasks", default=str(DEFAULT_TASKS_PATH), help="Path to tasks.json")
    parser.add_argument("--toy-repo", default=str(DEFAULT_TOY_REPO_PATH), help="Path to toy_repo")
    parser.add_argument("--output", default=str(DEFAULT_TRACES_PATH), help="Path to JSONL traces output")
    parser.add_argument(
        "--mode",
        choices=["fake", "live"],
        default=None,
        help="Execution mode (overrides IMPACT_GATE_MODE; default is 'fake').",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Model identifier (overrides IMPACT_GATE_MODEL).",
    )
    parser.add_argument(
        "--task-ids",
        default=None,
        help="Optional comma-separated subset of task IDs (e.g., t02,t07,t08). Default runs all tasks.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Preserve completed non-error records in --output and run only missing/errored tasks.",
    )
    args = parser.parse_args(argv)

    conditions = ["A", "B", "C"] if args.condition == "all" else [args.condition]
    selected_task_ids = [s.strip() for s in args.task_ids.split(",") if s.strip()] if args.task_ids else None
    records = run_benchmark(
        conditions=conditions,
        tasks_path=args.tasks,
        toy_repo_path=args.toy_repo,
        traces_path=args.output,
        model_name=args.model,
        mode=args.mode,
        task_ids=selected_task_ids,
        resume=args.resume,
    )
    print(format_summary_table(summarize_results(records)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
