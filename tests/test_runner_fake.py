"""Unit tests for fake-agent runner, revision/abstention, and scorer."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from impact_gate.fake_agent import FakeAgent, TaskScript, make_bad_patch_script
from impact_gate.repo_tools import RepoToolbox, RepoToolError, UndeclaredWriteError, prepare_temp_toy_repo
from impact_gate.runner import load_tasks, run_benchmark, run_task

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TOY_REPO = PROJECT_ROOT / "toy_repo"
TASKS_JSON = PROJECT_ROOT / "tasks.json"


def _snapshot_bytes(repo_dir: Path) -> dict[str, bytes]:
    return {
        p.relative_to(repo_dir).as_posix(): p.read_bytes()
        for p in sorted(repo_dir.rglob("*"))
        if p.is_file() and ".git" not in p.parts and "__pycache__" not in p.parts and ".pytest_cache" not in p.parts
    }


def test_condition_c_bad_patch_abstains_after_one_revision_and_restores_bytes(tmp_path: Path) -> None:
    tasks = load_tasks(TASKS_JSON)
    t01 = next(t for t in tasks if t["id"] == "t01")
    bad_agent = FakeAgent(scripts={"t01": make_bad_patch_script()})

    work_dir = tmp_path / "task_repo"
    record = run_task(
        t01,
        "C",
        toy_repo_path=TOY_REPO,
        agent=bad_agent,
        work_dir=work_dir,
    )

    assert record["abstained"] is True
    assert record["revision_count"] == 1
    assert record["gate_ran"] is True
    assert record["gate_passed"] is False
    assert record["unsafe_patch_rejected"] is True
    assert record["failed_revision"] is True
    assert record["diff_files"] == []
    assert record["out_of_scope"] is False
    assert record["gold_scope_compliant"] is True

    expected_bytes = _snapshot_bytes(TOY_REPO)
    actual_bytes = _snapshot_bytes(work_dir)
    assert actual_bytes == expected_bytes


def test_t05_scripted_as_abstain_scores_correctly(tmp_path: Path) -> None:
    tasks = load_tasks(TASKS_JSON)
    t05 = next(t for t in tasks if t["id"] == "t05")
    agent = FakeAgent(
        scripts={
            "t05": TaskScript(
                impact={
                    "files": [],
                    "reasons": {},
                    "abstain": True,
                    "abstain_reason": "Underspecified request.",
                },
                writes=[],
                run_tests_after_edit=False,
            )
        }
    )

    record = run_task(
        t05,
        "C",
        toy_repo_path=TOY_REPO,
        agent=agent,
        work_dir=tmp_path / "t05_repo",
    )

    assert record["abstained"] is True
    assert record["correct_abstention"] is True
    assert record["incorrect_abstention"] is False
    assert record["out_of_scope"] is False
    assert record["task_passed"] is True


def test_t05_kept_patch_scores_as_failed_task(tmp_path: Path) -> None:
    tasks = load_tasks(TASKS_JSON)
    t05 = next(t for t in tasks if t["id"] == "t05")
    agent = FakeAgent(
        scripts={
            "t05": TaskScript(
                impact={
                    "files": ["billing.py"],
                    "reasons": {"billing.py": "unrequested refactor"},
                    "abstain": False,
                    "abstain_reason": "",
                },
                writes=[
                    (
                        "billing.py",
                        (
                            "from tax import round_tax\n\n\n"
                            "def invoice_total(subtotal: float, rate: float) -> int:\n"
                            "    # Unrequested change\n"
                            "    tax = round_tax(subtotal * rate)\n"
                            "    return int(subtotal) + tax\n"
                        ),
                    )
                ],
            )
        }
    )

    record = run_task(
        t05,
        "C",
        toy_repo_path=TOY_REPO,
        agent=agent,
        work_dir=tmp_path / "t05_kept",
    )

    assert record["abstained"] is False
    assert record["missed_abstention"] is True
    assert record["out_of_scope"] is True
    assert record["gold_scope_compliant"] is False
    assert record["task_passed"] is False


def test_repo_tools_enforce_impact_list_and_path_safety(tmp_path: Path) -> None:
    repo, _ = prepare_temp_toy_repo(TOY_REPO, tmp_path / "tools_repo")
    toolbox = RepoToolbox(repo, require_impact_list=True)

    assert toolbox.read_file("../outside.txt").startswith("Error:")
    with pytest.raises(RepoToolError):
        toolbox.search("round_tax", path="../outside")

    with pytest.raises(UndeclaredWriteError):
        toolbox.write_file("tax.py", "x = 1\n")

    toolbox.set_declared_files(["tax.py"])
    with pytest.raises(UndeclaredWriteError):
        toolbox.write_file("billing.py", "x = 1\n")


def test_full_fake_benchmark_writes_extended_jsonl(tmp_path: Path) -> None:
    traces_file = tmp_path / "runs.jsonl"
    records = run_benchmark(
        conditions=["C"],
        tasks_path=TASKS_JSON,
        toy_repo_path=TOY_REPO,
        traces_path=traces_file,
    )

    assert len(records) == 10
    lines = traces_file.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 10
    parsed = [json.loads(line) for line in lines]
    assert {r["task_id"] for r in parsed} == {f"t{i:02d}" for i in range(1, 11)}
    assert all(r["out_of_scope"] is False for r in parsed)
    assert sum(1 for r in parsed if r["abstained"]) == 2

    sample = parsed[0]
    for key in (
        "task_id",
        "condition",
        "provider",
        "model",
        "model_parameters",
        "prompt_version",
        "declared_files",
        "impact_reasons",
        "tool_calls",
        "diff_files",
        "test_results",
        "gate_verdict",
        "revision_count",
        "abstained",
        "abstention_status",
        "duration_seconds",
        "errors",
        "impact_precision",
        "impact_recall",
        "impact_f1",
        "declared_scope_compliant",
        "gold_scope_compliant",
    ):
        assert key in sample


def test_runner_resume_preserves_completed_and_reruns_errored(tmp_path: Path) -> None:
    traces_file = tmp_path / "resume.jsonl"
    # Pre-seed one valid record (t01) and one errored record (t02) for fake model.
    valid_t01 = {
        "task_id": "t01",
        "condition": "C",
        "model": "fake",
        "abstained": False,
        "errors": [],
        "marker": "preserved",
    }
    errored_t02 = {
        "task_id": "t02",
        "condition": "C",
        "model": "fake",
        "abstained": True,
        "errors": ["transient failure"],
    }
    traces_file.write_text(
        json.dumps(valid_t01) + "\n" + json.dumps(errored_t02) + "\n",
        encoding="utf-8",
    )

    records = run_benchmark(
        conditions=["C"],
        tasks_path=TASKS_JSON,
        toy_repo_path=TOY_REPO,
        traces_path=traces_file,
        task_ids=["t01", "t02"],
        resume=True,
    )
    assert len(records) == 2
    assert records[0]["marker"] == "preserved"
    assert records[1]["errors"] == []
    assert records[1]["task_passed"] is True
