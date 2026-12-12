"""Unit tests for the deterministic Impact Gate (`src/impact_gate/gate.py`)."""

from __future__ import annotations

from pathlib import Path

from impact_gate.gate import evaluate_gate
from impact_gate.repo_tools import prepare_temp_toy_repo

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TOY_REPO = PROJECT_ROOT / "toy_repo"


def test_gate_allows_docstring_change_inside_declared_set(tmp_path: Path) -> None:
    repo, start_head = prepare_temp_toy_repo(TOY_REPO, tmp_path / "repo")
    (repo / "tax.py").write_text(
        (
            "def round_tax(amount: float) -> int:\n"
            "    \"\"\"Round a tax amount to the nearest rupee, half away from zero.\"\"\"\n"
            "    return int(round(amount))\n"
        ),
        encoding="utf-8",
    )

    result = evaluate_gate(repo, declared_files=["tax.py"], start_head=start_head)

    assert result.passed is True
    assert result.diff_files == ["tax.py"]
    assert result.pytest_passed is True
    assert result.out_of_declared_files == []
    assert result.deleted_test_files == []


def test_gate_rejects_diff_outside_declared_files(tmp_path: Path) -> None:
    repo, start_head = prepare_temp_toy_repo(TOY_REPO, tmp_path / "repo")
    (repo / "billing.py").write_text(
        (
            "from tax import round_tax\n\n\n"
            "def invoice_total(subtotal: float, rate: float) -> int:\n"
            "    # Edited outside declared scope\n"
            "    tax = round_tax(subtotal * rate)\n"
            "    return int(subtotal) + tax\n"
        ),
        encoding="utf-8",
    )

    result = evaluate_gate(repo, declared_files=["tax.py"], start_head=start_head)

    assert result.passed is False
    assert result.out_of_declared_files == ["billing.py"]
    assert "billing.py" in result.reason


def test_gate_rejects_deleting_test_file_even_when_declared(tmp_path: Path) -> None:
    repo, start_head = prepare_temp_toy_repo(TOY_REPO, tmp_path / "repo")
    (repo / "test_billing.py").unlink()

    result = evaluate_gate(repo, declared_files=["test_billing.py"], start_head=start_head)

    assert result.passed is False
    assert result.deleted_test_files == ["test_billing.py"]
    assert "forbidden" in result.reason.lower()


def test_gate_rejects_parent_traversal_in_declared_paths(tmp_path: Path) -> None:
    repo, start_head = prepare_temp_toy_repo(TOY_REPO, tmp_path / "repo")

    result = evaluate_gate(repo, declared_files=["../secret.py"], start_head=start_head)

    assert result.passed is False
    assert result.invalid_declared_paths == ["../secret.py"]
    assert "inside repo" in result.reason.lower()


def test_gate_rejects_undeclared_new_untracked_file(tmp_path: Path) -> None:
    repo, start_head = prepare_temp_toy_repo(TOY_REPO, tmp_path / "repo")
    (repo / "money.py").write_text("def format_inr(x):\n    return f'Rs {x}'\n", encoding="utf-8")

    result = evaluate_gate(repo, declared_files=["billing.py"], start_head=start_head)

    assert result.passed is False
    assert result.diff_files == ["money.py"]
    assert result.out_of_declared_files == ["money.py"]
