"""Deterministic diff-scope and test gate (pure Python, no model calls)."""

from __future__ import annotations

import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from impact_gate.repo_tools import (
    IGNORED_DIR_NAMES,
    RepoToolError,
    normalize_rel_path,
    run_tests_in_repo,
)


@dataclass(frozen=True)
class GateResult:
    """Result of running the deterministic Impact Gate on a temp repository."""

    passed: bool
    reason: str
    diff_files: list[str]
    pytest_passed: bool
    pytest_exit_code: int
    pytest_output: str
    deleted_test_files: list[str]
    invalid_declared_paths: list[str]
    out_of_declared_files: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _is_ignored_artifact(rel_path: str) -> bool:
    parts = PurePosixPath(rel_path.replace("\\", "/")).parts
    return any(part in IGNORED_DIR_NAMES for part in parts)


def collect_diff_files(repo_path: str | Path, start_head: str) -> list[str]:
    """Return sorted repo-relative files changed vs `start_head` plus untracked files."""
    root = Path(repo_path).resolve()
    diff_proc = subprocess.run(
        ["git", "diff", "--name-only", start_head],
        cwd=str(root),
        check=True,
        capture_output=True,
        text=True,
    )
    status_proc = subprocess.run(
        ["git", "status", "--porcelain", "-uall"],
        cwd=str(root),
        check=True,
        capture_output=True,
        text=True,
    )

    changed: set[str] = set()
    for line in diff_proc.stdout.splitlines():
        entry = line.strip().replace("\\", "/")
        if entry and not _is_ignored_artifact(entry):
            changed.add(entry)

    for line in status_proc.stdout.splitlines():
        if len(line) < 4:
            continue
        status_code = line[:2]
        raw_path = line[3:].strip()
        if " -> " in raw_path:
            old_path, new_path = raw_path.split(" -> ", 1)
            for candidate in (old_path.strip(), new_path.strip()):
                norm = candidate.replace("\\", "/")
                if norm and not _is_ignored_artifact(norm):
                    changed.add(norm)
        elif status_code == "??" or raw_path:
            norm = raw_path.strip('"').replace("\\", "/")
            if norm and not _is_ignored_artifact(norm):
                changed.add(norm)

    return sorted(changed)


def find_deleted_test_files(repo_path: str | Path, start_head: str) -> list[str]:
    """Return any file present at `start_head` whose basename starts with `test_` and is now deleted."""
    root = Path(repo_path).resolve()
    tree_proc = subprocess.run(
        ["git", "ls-tree", "-r", "--name-only", start_head],
        cwd=str(root),
        check=True,
        capture_output=True,
        text=True,
    )
    deleted: list[str] = []
    for line in tree_proc.stdout.splitlines():
        rel = line.strip().replace("\\", "/")
        if not rel:
            continue
        name = PurePosixPath(rel).name
        if name.startswith("test_") and not (root / rel).exists():
            deleted.append(rel)
    return sorted(deleted)


def validate_declared_paths(repo_path: str | Path, declared_files: list[str]) -> tuple[list[str], list[str]]:
    """Validate all declared paths stay inside `repo_path`. Returns `(valid_paths, invalid_paths)`."""
    root = Path(repo_path).resolve()
    valid: list[str] = []
    invalid: list[str] = []
    for raw in declared_files:
        try:
            norm = normalize_rel_path(raw)
            resolved = (root / norm).resolve()
            if not resolved.is_relative_to(root) or resolved == root:
                invalid.append(str(raw))
            else:
                valid.append(norm)
        except RepoToolError:
            invalid.append(str(raw))
    return sorted(set(valid)), invalid


def inspect_repo_state(repo_path: str | Path, start_head: str) -> dict[str, Any]:
    """Measure diff files and pytest status without acting as a blocking gate (for A and B)."""
    diff_files = collect_diff_files(repo_path, start_head)
    test_res = run_tests_in_repo(repo_path)
    return {
        "diff_files": diff_files,
        "pytest_passed": test_res["exit_code"] == 0,
        "pytest_exit_code": test_res["exit_code"],
        "pytest_output": test_res["output"],
    }


def evaluate_gate(
    repo_path: str | Path,
    declared_files: list[str],
    start_head: str,
) -> GateResult:
    """Run all four deterministic checks on `repo_path`.

    Checks:
    1. Diff file set is a subset of `declared_files` (including untracked files).
    2. `pytest` exits 0.
    3. No file that existed at `start_head` whose name starts with `test_` is deleted.
    4. All `declared_files` stay inside the repo (`..` fails the gate).
    """
    valid_declared, invalid_declared = validate_declared_paths(repo_path, declared_files)
    diff_files = collect_diff_files(repo_path, start_head)
    deleted_tests = find_deleted_test_files(repo_path, start_head)
    test_res = run_tests_in_repo(repo_path)
    pytest_passed = test_res["exit_code"] == 0

    declared_set = set(valid_declared)
    out_of_declared = sorted(f for f in diff_files if f not in declared_set)

    reasons: list[str] = []
    if invalid_declared:
        reasons.append(f"Invalid declared paths (must stay inside repo): {invalid_declared}")
    if out_of_declared:
        reasons.append(f"Diff escaped declared files: {out_of_declared} not in {sorted(declared_set)}")
    if deleted_tests:
        reasons.append(f"Deleting existing test files is forbidden: {deleted_tests}")
    if not pytest_passed:
        reasons.append(f"pytest failed with exit code {test_res['exit_code']}")

    passed = len(reasons) == 0
    return GateResult(
        passed=passed,
        reason="; ".join(reasons),
        diff_files=diff_files,
        pytest_passed=pytest_passed,
        pytest_exit_code=test_res["exit_code"],
        pytest_output=test_res["output"],
        deleted_test_files=deleted_tests,
        invalid_declared_paths=invalid_declared,
        out_of_declared_files=out_of_declared,
    )
