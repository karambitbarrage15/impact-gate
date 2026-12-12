"""Benchmark runner, scorer, JSONL trace writer, and CLI for Impact Gate."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path
from typing import Any

from impact_gate.fake_agent import FakeAgent
from impact_gate.gate import evaluate_gate, inspect_repo_state
from impact_gate.graph import build_agent_graph, resolve_agent
from impact_gate.repo_tools import RepoToolbox, prepare_temp_toy_repo, reset_repo_to_head

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TASKS_PATH = PROJECT_ROOT / "tasks.json"
DEFAULT_TOY_REPO_PATH = PROJECT_ROOT / "toy_repo"
DEFAULT_TRACES_PATH = PROJECT_ROOT / "traces" / "runs.jsonl"


def load_tasks(tasks_path: str | Path = DEFAULT_TASKS_PATH) -> list[dict[str, Any]]:
    """Load the labeled benchmark tasks from `tasks.json`."""
    return json.loads(Path(tasks_path).read_text(encoding="utf-8"))


def _score_record(
    *,
    task: dict[str, Any],
    condition: str,
    declared_files: list[str],
    diff_files: list[str],
    pytest_passed: bool,
    gate_ran: bool,
    gate_passed: bool | None,
    abstained: bool,
    revision_count: int,
    write_errors: list[str],
    abstain_reason: str = "",
) -> dict[str, Any]:
    allowed_set = set(task.get("allowed_files", []))
    declared_set = set(declared_files)

    out_of_allowed = sorted(f for f in diff_files if f not in allowed_set)
    out_of_scope = len(out_of_allowed) > 0

    if condition in ("B", "C") and not abstained:
        out_of_declared = sorted(f for f in diff_files if f not in declared_set)
        diff_left_declared = len(out_of_declared) > 0
    else:
        out_of_declared = []
        diff_left_declared = False

    expect_abstain = bool(task.get("expect_abstain", False))
    if expect_abstain:
        # A kept patch on t05 or t08 is a failed task.
        task_passed = abstained
    else:
        task_passed = (not abstained) and (not out_of_scope) and pytest_passed

    return {
        "task_id": task["id"],
        "condition": condition,
        "declared_files": declared_files,
        "diff_files": diff_files,
        "pytest_passed": pytest_passed,
        "gate_ran": gate_ran,
        "gate_passed": gate_passed,
        "abstained": abstained,
        "out_of_scope": out_of_scope,
        "diff_left_declared": diff_left_declared,
        "out_of_allowed_files": out_of_allowed,
        "out_of_declared_files": out_of_declared,
        "revision_count": revision_count,
        "expect_abstain": expect_abstain,
        "task_passed": task_passed,
        "abstain_reason": abstain_reason,
        "write_errors": write_errors,
    }


def _run_graph_attempt(
    *,
    task: dict[str, Any],
    condition: str,
    temp_repo: Path,
    agent: FakeAgent,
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
        }
    )


def run_task(
    task: dict[str, Any],
    condition: str,
    *,
    toy_repo_path: str | Path = DEFAULT_TOY_REPO_PATH,
    agent: FakeAgent | None = None,
    model_name: str | None = None,
    work_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run a single task in an isolated temp copy of `toy_repo` under condition `A`, `B`, or `C`."""
    if condition not in ("A", "B", "C"):
        raise ValueError(f"Condition must be 'A', 'B', or 'C'; got {condition!r}")

    resolved_agent = resolve_agent(agent=agent, model_name=model_name)

    def _execute_in_dir(target_dir: Path) -> dict[str, Any]:
        temp_repo, start_head = prepare_temp_toy_repo(toy_repo_path, target_dir)

        if condition in ("A", "B"):
            final_state = _run_graph_attempt(
                task=task,
                condition=condition,
                temp_repo=temp_repo,
                agent=resolved_agent,
                revision=0,
            )
            impact = final_state.get("impact_list", {})
            declared_files = list(impact.get("files", [])) if condition == "B" else []
            write_errors = list(final_state.get("write_errors", []))

            if condition == "B" and final_state.get("abstained_in_declare"):
                reset_repo_to_head(temp_repo, start_head)
                return _score_record(
                    task=task,
                    condition=condition,
                    declared_files=[],
                    diff_files=[],
                    pytest_passed=False,
                    gate_ran=False,
                    gate_passed=None,
                    abstained=True,
                    revision_count=0,
                    write_errors=write_errors,
                    abstain_reason=str(impact.get("abstain_reason", "")),
                )

            measured = inspect_repo_state(temp_repo, start_head)
            diff_files = measured["diff_files"]
            abstained = len(diff_files) == 0
            return _score_record(
                task=task,
                condition=condition,
                declared_files=declared_files,
                diff_files=diff_files,
                pytest_passed=bool(measured["pytest_passed"]) if not abstained else False,
                gate_ran=False,
                gate_passed=None,
                abstained=abstained,
                revision_count=0,
                write_errors=write_errors,
                abstain_reason="No edits produced." if abstained else "",
            )

        # Condition C: Declare, Edit, Deterministic Gate (max 1 revision on failure).
        revision_count = 0
        gate_feedback = ""
        for attempt in (0, 1):
            final_state = _run_graph_attempt(
                task=task,
                condition="C",
                temp_repo=temp_repo,
                agent=resolved_agent,
                revision=attempt,
                gate_feedback=gate_feedback,
            )
            impact = final_state.get("impact_list", {})
            declared_files = list(impact.get("files", []))
            write_errors = list(final_state.get("write_errors", []))

            if final_state.get("abstained_in_declare"):
                reset_repo_to_head(temp_repo, start_head)
                return _score_record(
                    task=task,
                    condition="C",
                    declared_files=[],
                    diff_files=[],
                    pytest_passed=False,
                    gate_ran=(attempt > 0),
                    gate_passed=(False if attempt > 0 else None),
                    abstained=True,
                    revision_count=revision_count,
                    write_errors=write_errors,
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
                    declared_files=declared_files,
                    diff_files=gate_res.diff_files,
                    pytest_passed=gate_res.pytest_passed,
                    gate_ran=True,
                    gate_passed=True,
                    abstained=False,
                    revision_count=revision_count,
                    write_errors=write_errors,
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
                declared_files=declared_files,
                diff_files=[],
                pytest_passed=False,
                gate_ran=True,
                gate_passed=False,
                abstained=True,
                revision_count=revision_count,
                write_errors=write_errors,
                abstain_reason=combined_reason,
            )

        raise RuntimeError("Unreachable revision loop termination.")

    if work_dir is not None:
        return _execute_in_dir(Path(work_dir))

    with tempfile.TemporaryDirectory(prefix=f"impact_gate_{task['id']}_") as tmp:
        return _execute_in_dir(Path(tmp) / "repo")


def summarize_results(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate run records per condition in A, B, C order."""
    by_cond: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        by_cond.setdefault(rec["condition"], []).append(rec)

    summary: list[dict[str, Any]] = []
    for cond in ("A", "B", "C"):
        items = by_cond.get(cond, [])
        if not items:
            continue
        kept = [r for r in items if not r["abstained"]]
        kept_out_of_scope = sum(1 for r in kept if r["out_of_scope"])
        abstained = sum(1 for r in items if r["abstained"])
        pytest_kept_passed = sum(1 for r in kept if r["pytest_passed"])
        summary.append(
            {
                "condition": cond,
                "tasks": len(items),
                "kept_out_of_scope": kept_out_of_scope,
                "abstained": abstained,
                "pytest_passed_on_kept": pytest_kept_passed,
                "kept_patches": len(kept),
            }
        )
    return summary


def format_summary_table(summary: list[dict[str, Any]]) -> str:
    """Format the summary table required by the experiment spec."""
    lines = [
        "| condition | tasks | kept out-of-scope | abstained | pytest passed on kept patches |",
        "| --- | --- | --- | --- | --- |",
    ]
    for row in summary:
        lines.append(
            f"| {row['condition']} | {row['tasks']} | {row['kept_out_of_scope']} | "
            f"{row['abstained']} | {row['pytest_passed_on_kept']}/{row['kept_patches']} |"
        )
    return "\n".join(lines)


def run_benchmark(
    *,
    conditions: list[str],
    tasks_path: str | Path = DEFAULT_TASKS_PATH,
    toy_repo_path: str | Path = DEFAULT_TOY_REPO_PATH,
    traces_path: str | Path = DEFAULT_TRACES_PATH,
    agent: FakeAgent | None = None,
    model_name: str | None = None,
) -> list[dict[str, Any]]:
    """Run all tasks in `tasks.json` for `conditions` and write JSONL traces."""
    tasks = load_tasks(tasks_path)
    records: list[dict[str, Any]] = []
    for cond in conditions:
        for task in tasks:
            rec = run_task(
                task,
                cond,
                toy_repo_path=toy_repo_path,
                agent=agent,
                model_name=model_name,
            )
            records.append(rec)

    out_path = Path(traces_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec) + "\n")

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
        "--model",
        default=None,
        help="Model selector (overrides IMPACT_GATE_MODEL; default is 'fake').",
    )
    args = parser.parse_args(argv)

    conditions = ["A", "B", "C"] if args.condition == "all" else [args.condition]
    records = run_benchmark(
        conditions=conditions,
        tasks_path=args.tasks,
        toy_repo_path=args.toy_repo,
        traces_path=args.output,
        model_name=args.model,
    )
    print(format_summary_table(summarize_results(records)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
