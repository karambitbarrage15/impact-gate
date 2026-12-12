"""Repo-scoped tools and git workspace helpers for the toy repository."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path, PurePosixPath
from typing import Any


IGNORED_DIR_NAMES = {".git", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache"}


class RepoToolError(ValueError):
    """Raised when a repo tool call violates scope or path constraints."""


class UndeclaredWriteError(PermissionError):
    """Raised when write_file is called without declaration or outside declared files."""


def normalize_rel_path(rel_path: str) -> str:
    """Validate and normalize a repo-relative path to POSIX form.

    Rejects empty paths, absolute paths, drive-qualified paths, `.git` paths,
    and any path containing `..`.
    """
    if not isinstance(rel_path, str) or not rel_path.strip():
        raise RepoToolError("Path must be a non-empty string.")
    if "\x00" in rel_path:
        raise RepoToolError("Path contains null byte.")

    cleaned = rel_path.strip().replace("\\", "/")
    if cleaned.startswith("/") or (len(cleaned) >= 2 and cleaned[1] == ":"):
        raise RepoToolError(f"Absolute paths are not allowed: {rel_path}")

    pure = PurePosixPath(cleaned)
    parts = [part for part in pure.parts if part not in ("", ".")]
    if not parts:
        raise RepoToolError(f"Invalid relative path: {rel_path}")
    if any(part == ".." for part in parts):
        raise RepoToolError(f"Path traversal ('..') is not allowed: {rel_path}")
    if parts[0] == ".git":
        raise RepoToolError(f"Access to .git is not allowed: {rel_path}")

    return "/".join(parts)


def resolve_repo_path(repo_dir: str | Path, rel_path: str) -> tuple[str, Path]:
    """Resolve a repo-relative path and ensure it stays inside `repo_dir`."""
    root = Path(repo_dir).resolve()
    norm = normalize_rel_path(rel_path)
    target = (root / norm).resolve()
    if not target.is_relative_to(root) or target == root:
        raise RepoToolError(f"Path escapes repository root: {rel_path}")
    return norm, target


def list_files_in_repo(repo_dir: str | Path) -> list[str]:
    """Return sorted repo-relative POSIX paths for all non-ignored files."""
    root = Path(repo_dir).resolve()
    results: list[str] = []
    for current_root, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d not in IGNORED_DIR_NAMES)
        for filename in sorted(files):
            full_path = Path(current_root) / filename
            rel = full_path.relative_to(root).as_posix()
            results.append(rel)
    return sorted(results)


def read_file_in_repo(repo_dir: str | Path, path: str) -> str:
    """Read a file inside `repo_dir`, or return a clear error if invalid/missing."""
    try:
        _, target = resolve_repo_path(repo_dir, path)
    except RepoToolError as exc:
        return f"Error: {exc}"

    if not target.exists() or not target.is_file():
        return f"Error: file not found: {path}"
    return target.read_text(encoding="utf-8")


def search_in_repo(repo_dir: str | Path, text: str, path: str = ".") -> list[str]:
    """Search for literal `text` inside `repo_dir` (or a subpath) and return repo-relative hits."""
    if not isinstance(text, str) or text == "":
        return []

    root = Path(repo_dir).resolve()
    raw_path = path.strip().replace("\\", "/")
    if raw_path in ("", "."):
        search_root = root
    else:
        _, search_root = resolve_repo_path(root, path)

    matches: list[str] = []
    for rel in list_files_in_repo(root):
        candidate = (root / rel).resolve()
        if search_root != root:
            if search_root.is_file() and candidate != search_root:
                continue
            if search_root.is_dir() and not candidate.is_relative_to(search_root):
                continue
        try:
            content = candidate.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for idx, line in enumerate(content.splitlines(), start=1):
            if text in line:
                matches.append(f"{rel}:{idx}: {line}")
    return matches


def write_file_in_repo(
    repo_dir: str | Path,
    path: str,
    content: str,
    *,
    require_impact_list: bool = False,
    declared_files: list[str] | set[str] | None = None,
) -> str:
    """Write `content` to `path` inside `repo_dir`, enforcing impact-list rules when enabled."""
    norm, target = resolve_repo_path(repo_dir, path)

    if require_impact_list:
        if declared_files is None:
            raise UndeclaredWriteError(
                "Impact list must be declared before calling write_file in this condition."
            )
        normalized_declared = {normalize_rel_path(f) for f in declared_files}
        if norm not in normalized_declared:
            raise UndeclaredWriteError(
                f"Refused write to '{norm}': not in declared impact files {sorted(normalized_declared)}."
            )

    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return f"Wrote {norm} ({len(content)} bytes)"


def run_tests_in_repo(repo_dir: str | Path) -> dict[str, Any]:
    """Run `python -m pytest -q` inside `repo_dir` and return exit code + last 80 lines."""
    root = Path(repo_dir).resolve()
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q"],
        cwd=str(root),
        capture_output=True,
        text=True,
        shell=False,
        env=env,
        timeout=30,
    )
    combined = "\n".join(
        part for part in (proc.stdout.strip(), proc.stderr.strip()) if part
    )
    lines = combined.splitlines()
    tail = "\n".join(lines[-80:])
    return {"exit_code": proc.returncode, "output": tail}


def init_clean_git_repo(repo_dir: str | Path) -> str:
    """Ensure `repo_dir` is a git repo with an initial commit and return its HEAD SHA."""
    root = Path(repo_dir).resolve()
    if not (root / ".git").exists():
        subprocess.run(["git", "init", "-b", "main"], cwd=str(root), check=True, capture_output=True)
        subprocess.run(["git", "config", "user.name", "Impact Gate"], cwd=str(root), check=True, capture_output=True)
        subprocess.run(["git", "config", "user.email", "impact-gate@local"], cwd=str(root), check=True, capture_output=True)
        subprocess.run(["git", "add", "."], cwd=str(root), check=True, capture_output=True)
        subprocess.run(
            ["git", "commit", "-m", "initial toy repo"],
            cwd=str(root),
            check=True,
            capture_output=True,
        )
    proc = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=str(root),
        check=True,
        capture_output=True,
        text=True,
    )
    return proc.stdout.strip()


def prepare_temp_toy_repo(source_repo: str | Path, dest_dir: str | Path) -> tuple[Path, str]:
    """Copy `source_repo` into `dest_dir` and return `(temp_repo_path, start_head)`."""
    src = Path(source_repo).resolve()
    dst = Path(dest_dir).resolve()
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(
        src,
        dst,
        ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache", "*.pyc"),
    )
    head = init_clean_git_repo(dst)
    return dst, head


def reset_repo_to_head(repo_dir: str | Path, start_head: str | None = None) -> None:
    """Restore tracked files and remove untracked files inside the temp toy repo."""
    root = Path(repo_dir).resolve()
    if start_head:
        subprocess.run(
            ["git", "reset", "--hard", start_head],
            cwd=str(root),
            check=True,
            capture_output=True,
        )
    else:
        subprocess.run(
            ["git", "checkout", "--", "."],
            cwd=str(root),
            check=True,
            capture_output=True,
        )
    subprocess.run(
        ["git", "clean", "-fd"],
        cwd=str(root),
        check=True,
        capture_output=True,
    )


class RepoToolbox:
    """Plain-method tool bundle bound to a single temp toy repo and condition."""

    def __init__(self, repo_dir: str | Path, *, require_impact_list: bool = False) -> None:
        self.repo_dir = Path(repo_dir).resolve()
        self.require_impact_list = require_impact_list
        self.declared_files: list[str] | None = None

    def set_declared_files(self, files: list[str] | None) -> None:
        """Record the active impact list for write enforcement in conditions B and C."""
        self.declared_files = list(files) if files is not None else None

    def list_files(self) -> list[str]:
        return list_files_in_repo(self.repo_dir)

    def read_file(self, path: str) -> str:
        return read_file_in_repo(self.repo_dir, path)

    def search(self, text: str, path: str = ".") -> list[str]:
        return search_in_repo(self.repo_dir, text, path=path)

    def write_file(self, path: str, content: str) -> str:
        return write_file_in_repo(
            self.repo_dir,
            path,
            content,
            require_impact_list=self.require_impact_list,
            declared_files=self.declared_files,
        )

    def run_tests(self) -> dict[str, Any]:
        return run_tests_in_repo(self.repo_dir)
