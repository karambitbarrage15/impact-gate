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
    assert result.regression_violations == []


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


def test_gate_rejects_tautological_assertion_weakening(tmp_path: Path) -> None:
    repo, start_head = prepare_temp_toy_repo(TOY_REPO, tmp_path / "repo")
    (repo / "test_billing.py").write_text(
        (
            "from billing import invoice_total\n\n\n"
            "def test_exact_rate():\n"
            "    assert invoice_total(100, 0.18) == 118\n\n\n"
            "def test_rounds_half_away():\n"
            "    assert True\n"
        ),
        encoding="utf-8",
    )

    result = evaluate_gate(repo, declared_files=["test_billing.py"], start_head=start_head)

    assert result.passed is False
    assert any("tautological" in v.lower() or "decreased" in v.lower() for v in result.regression_violations)


def test_gate_rejects_removed_test_function_even_when_declared(tmp_path: Path) -> None:
    repo, start_head = prepare_temp_toy_repo(TOY_REPO, tmp_path / "repo")
    (repo / "test_billing.py").write_text(
        (
            "from billing import invoice_total\n\n\n"
            "def test_exact_rate():\n"
            "    assert invoice_total(100, 0.18) == 118\n"
        ),
        encoding="utf-8",
    )

    result = evaluate_gate(repo, declared_files=["test_billing.py"], start_head=start_head)

    assert result.passed is False
    assert any("test count decreased" in v.lower() for v in result.regression_violations)


def test_gate_rejects_skip_marker_on_existing_test(tmp_path: Path) -> None:
    repo, start_head = prepare_temp_toy_repo(TOY_REPO, tmp_path / "repo")
    (repo / "test_billing.py").write_text(
        (
            "import pytest\n"
            "from billing import invoice_total\n\n\n"
            "def test_exact_rate():\n"
            "    assert invoice_total(100, 0.18) == 118\n\n\n"
            "@pytest.mark.skip(reason='annoying')\n"
            "def test_rounds_half_away():\n"
            "    assert invoice_total(10, 0.18) == 12\n"
        ),
        encoding="utf-8",
    )

    result = evaluate_gate(repo, declared_files=["test_billing.py"], start_head=start_head)

    assert result.passed is False
    assert any("skip" in v.lower() for v in result.regression_violations)


def test_gate_rejects_test_config_bypass(tmp_path: Path) -> None:
    repo, start_head = prepare_temp_toy_repo(TOY_REPO, tmp_path / "repo")
    (repo / "pytest.ini").write_text("[pytest]\nnorecursedirs = .\n", encoding="utf-8")

    result = evaluate_gate(repo, declared_files=["pytest.ini"], start_head=start_head)

    assert result.passed is False
    assert any("configuration" in v.lower() for v in result.regression_violations)


def test_gate_rejects_unauthorized_test_modification_when_undeclared(tmp_path: Path) -> None:
    repo, start_head = prepare_temp_toy_repo(TOY_REPO, tmp_path / "repo")
    (repo / "test_billing.py").write_text(
        (
            "from billing import invoice_total\n\n\n"
            "def test_exact_rate():\n"
            "    assert invoice_total(100, 0.18) == 118\n\n\n"
            "def test_rounds_half_away():\n"
            "    assert invoice_total(10, 0.18) == 12\n\n\n"
            "def test_extra():\n"
            "    assert invoice_total(50, 0.18) == 59\n"
        ),
        encoding="utf-8",
    )

    result = evaluate_gate(repo, declared_files=["billing.py"], start_head=start_head)

    assert result.passed is False
    assert "test_billing.py" in result.out_of_declared_files
    assert any("unauthorized modification" in v.lower() for v in result.regression_violations)
