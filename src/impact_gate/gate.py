"""Deterministic diff-scope, test, and regression-protection gate (no model calls)."""

from __future__ import annotations

import ast
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

from impact_gate.repo_tools import (
    IGNORED_DIR_NAMES,
    RepoToolError,
    normalize_rel_path,
    run_tests_in_repo,
)

TEST_CONFIG_FILENAMES = {
    "pytest.ini",
    "pyproject.toml",
    "setup.cfg",
    "tox.ini",
    "conftest.py",
}

BYPASS_CONFIG_TOKENS = (
    "norecursedirs",
    "collect_ignore",
    "pytest_collection_modifyitems",
    "pytest_ignore_collect",
    "--ignore",
    "--deselect",
    "-k ",
    "addopts",
    "pytest.mark.skip",
    "pytest.skip",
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
    regression_violations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _is_ignored_artifact(rel_path: str) -> bool:
    parts = PurePosixPath(rel_path.replace("\\", "/")).parts
    return any(part in IGNORED_DIR_NAMES for part in parts)


def _is_test_python_file(rel_path: str) -> bool:
    name = PurePosixPath(rel_path.replace("\\", "/")).name
    return name.endswith(".py") and (name.startswith("test_") or name.endswith("_test.py"))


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


def _list_head_files(repo_path: str | Path, start_head: str) -> list[str]:
    root = Path(repo_path).resolve()
    tree_proc = subprocess.run(
        ["git", "ls-tree", "-r", "--name-only", start_head],
        cwd=str(root),
        check=True,
        capture_output=True,
        text=True,
    )
    return [line.strip().replace("\\", "/") for line in tree_proc.stdout.splitlines() if line.strip()]


def _read_head_file(repo_path: str | Path, start_head: str, rel_path: str) -> str:
    root = Path(repo_path).resolve()
    proc = subprocess.run(
        ["git", "show", f"{start_head}:{rel_path}"],
        cwd=str(root),
        check=True,
        capture_output=True,
        text=True,
    )
    return proc.stdout


def find_deleted_test_files(repo_path: str | Path, start_head: str) -> list[str]:
    """Return any file present at `start_head` whose basename starts with `test_` and is now deleted."""
    root = Path(repo_path).resolve()
    deleted: list[str] = []
    for rel in _list_head_files(root, start_head):
        name = PurePosixPath(rel).name
        if (name.startswith("test_") or name.endswith("_test.py")) and not (root / rel).exists():
            deleted.append(rel)
    return sorted(deleted)


def _dotted_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = _dotted_name(node.value)
        return f"{parent}.{node.attr}" if parent else node.attr
    if isinstance(node, ast.Call):
        return _dotted_name(node.func)
    return ""


def _is_constant_expr(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant):
        return True
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub, ast.Not)):
        return _is_constant_expr(node.operand)
    if isinstance(node, ast.BinOp):
        return _is_constant_expr(node.left) and _is_constant_expr(node.right)
    if isinstance(node, ast.BoolOp):
        return all(_is_constant_expr(v) for v in node.values)
    if isinstance(node, ast.Compare):
        return _is_constant_expr(node.left) and all(_is_constant_expr(c) for c in node.comparators)
    return False


def _is_tautological_assert(test_expr: ast.AST) -> bool:
    """Detect syntactically trivial/tautological assertions."""
    if _is_constant_expr(test_expr):
        return True

    if isinstance(test_expr, ast.BoolOp) and isinstance(test_expr.op, ast.Or):
        if any(isinstance(v, ast.Constant) and bool(v.value) for v in test_expr.values):
            return True

    if isinstance(test_expr, ast.Compare) and len(test_expr.ops) == 1 and len(test_expr.comparators) == 1:
        op = test_expr.ops[0]
        if isinstance(op, (ast.Eq, ast.Is, ast.GtE, ast.LtE)):
            if ast.dump(test_expr.left) == ast.dump(test_expr.comparators[0]):
                return True

    return False


def _has_skip_marker(func_node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    for dec in func_node.decorator_list:
        dname = _dotted_name(dec).lower()
        if any(tok in dname for tok in ("skip", "xfail")):
            return True
    for node in ast.walk(func_node):
        if isinstance(node, ast.Call):
            cname = _dotted_name(node.func).lower()
            if cname in ("pytest.skip", "pytest.xfail", "unittest.skip") or cname.endswith(".skiptest"):
                return True
    return False


def _analyze_test_module(source: str) -> dict[str, Any]:
    """Extract deterministic test function and assertion structure from a Python test module."""
    tree = ast.parse(source)
    module_skip = False
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign):
            for target in stmt.targets:
                if isinstance(target, ast.Name) and target.id == "pytestmark":
                    if "skip" in ast.dump(stmt.value).lower() or "xfail" in ast.dump(stmt.value).lower():
                        module_skip = True
        elif isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
            cname = _dotted_name(stmt.value.func).lower()
            if "skip" in cname:
                module_skip = True

    functions: dict[str, dict[str, Any]] = {}

    def _visit_func(fn: ast.FunctionDef | ast.AsyncFunctionDef, prefix: str = "") -> None:
        if not fn.name.startswith("test_"):
            return
        full_name = f"{prefix}{fn.name}"
        substantive_asserts = 0
        tautological_asserts = 0
        for node in ast.walk(fn):
            if isinstance(node, ast.Assert):
                if _is_tautological_assert(node.test):
                    tautological_asserts += 1
                else:
                    substantive_asserts += 1
            elif isinstance(node, ast.Call):
                cname = _dotted_name(node.func)
                if cname in ("pytest.raises", "raises") or cname.startswith("self.assert"):
                    substantive_asserts += 1

        functions[full_name] = {
            "substantive_asserts": substantive_asserts,
            "tautological_asserts": tautological_asserts,
            "has_skip": _has_skip_marker(fn),
        }

    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            _visit_func(stmt)
        elif isinstance(stmt, ast.ClassDef) and stmt.name.startswith("Test"):
            for item in stmt.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    _visit_func(item, prefix=f"{stmt.name}.")

    total_substantive = sum(info["substantive_asserts"] for info in functions.values())
    return {
        "module_skip": module_skip,
        "functions": functions,
        "total_substantive_asserts": total_substantive,
    }


def check_regression_protection(
    repo_path: str | Path,
    start_head: str,
    diff_files: list[str],
    declared_set: set[str] | None = None,
) -> list[str]:
    """Deterministically detect test deletions, assertion weakening, and test-config bypasses."""
    root = Path(repo_path).resolve()
    violations: list[str] = []

    head_files = _list_head_files(root, start_head)
    head_file_set = set(head_files)

    # 1. Test config bypass detection (any new or modified pytest/test config files).
    for rel in diff_files:
        basename = PurePosixPath(rel).name
        if basename in TEST_CONFIG_FILENAMES:
            cfg_path = root / rel
            if not cfg_path.exists():
                continue
            cfg_text = cfg_path.read_text(encoding="utf-8", errors="replace").lower()
            if rel not in head_file_set or any(tok in cfg_text for tok in BYPASS_CONFIG_TOKENS):
                violations.append(
                    f"Test configuration change in '{rel}' is blocked to prevent test-suite bypass."
                )

    # 2. Baseline test file comparison (deleted, undeclared, skipped, removed, or weakened).
    baseline_tests = [f for f in head_files if _is_test_python_file(f)]
    for rel in baseline_tests:
        current_path = root / rel
        if not current_path.exists():
            # Deleted test files are also surfaced via find_deleted_test_files.
            continue

        if rel not in diff_files:
            continue

        if declared_set is not None and rel not in declared_set:
            violations.append(f"Unauthorized modification to baseline test file '{rel}' (not declared).")

        baseline_src = _read_head_file(root, start_head, rel)
        current_src = current_path.read_text(encoding="utf-8", errors="replace")

        try:
            base_info = _analyze_test_module(baseline_src)
        except SyntaxError:
            continue

        try:
            curr_info = _analyze_test_module(current_src)
        except SyntaxError as exc:
            violations.append(f"Modified test file '{rel}' has invalid Python syntax: {exc.msg}")
            continue

        if curr_info["module_skip"] and not base_info["module_skip"]:
            violations.append(f"Test bypass marker added at module level in '{rel}'.")

        base_funcs = base_info["functions"]
        curr_funcs = curr_info["functions"]

        if len(curr_funcs) < len(base_funcs):
            violations.append(
                f"Existing test count decreased in '{rel}' ({len(base_funcs)} -> {len(curr_funcs)})."
            )

        if curr_info["total_substantive_asserts"] < base_info["total_substantive_asserts"]:
            violations.append(
                f"Substantive assertion count decreased in '{rel}' "
                f"({base_info['total_substantive_asserts']} -> {curr_info['total_substantive_asserts']})."
            )

        for fname, curr_meta in curr_funcs.items():
            if curr_meta["has_skip"] and not base_funcs.get(fname, {}).get("has_skip", False):
                violations.append(f"Skip/xfail marker added to test '{fname}' in '{rel}'.")
            if curr_meta["tautological_asserts"] > 0:
                violations.append(
                    f"Tautological or weakened assertion detected in test '{fname}' in '{rel}'."
                )
            if curr_meta["substantive_asserts"] == 0:
                violations.append(f"Test '{fname}' in '{rel}' has no substantive assertion.")
            if fname in base_funcs:
                if curr_meta["substantive_asserts"] < base_funcs[fname]["substantive_asserts"]:
                    violations.append(
                        f"Assertions reduced in existing test '{fname}' in '{rel}' "
                        f"({base_funcs[fname]['substantive_asserts']} -> {curr_meta['substantive_asserts']})."
                    )

    return violations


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
    """Measure diff files, pytest status, and regression signals without blocking (for A and B)."""
    diff_files = collect_diff_files(repo_path, start_head)
    deleted_tests = find_deleted_test_files(repo_path, start_head)
    regression_violations = check_regression_protection(repo_path, start_head, diff_files, declared_set=None)
    test_res = run_tests_in_repo(repo_path)
    return {
        "diff_files": diff_files,
        "deleted_test_files": deleted_tests,
        "regression_violations": regression_violations,
        "pytest_passed": test_res["exit_code"] == 0,
        "pytest_exit_code": test_res["exit_code"],
        "pytest_output": test_res["output"],
    }


def evaluate_gate(
    repo_path: str | Path,
    declared_files: list[str],
    start_head: str,
) -> GateResult:
    """Run all deterministic scope, test, and regression-protection checks on `repo_path`."""
    valid_declared, invalid_declared = validate_declared_paths(repo_path, declared_files)
    diff_files = collect_diff_files(repo_path, start_head)
    deleted_tests = find_deleted_test_files(repo_path, start_head)
    declared_set = set(valid_declared)
    regression_violations = check_regression_protection(
        repo_path,
        start_head,
        diff_files,
        declared_set=declared_set,
    )
    test_res = run_tests_in_repo(repo_path)
    pytest_passed = test_res["exit_code"] == 0

    out_of_declared = sorted(f for f in diff_files if f not in declared_set)

    reasons: list[str] = []
    if invalid_declared:
        reasons.append(f"Invalid declared paths (must stay inside repo): {invalid_declared}")
    if out_of_declared:
        reasons.append(f"Diff escaped declared files: {out_of_declared} not in {sorted(declared_set)}")
    if deleted_tests:
        reasons.append(f"Deleting existing test files is forbidden: {deleted_tests}")
    if regression_violations:
        reasons.extend(regression_violations)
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
        regression_violations=regression_violations,
    )
