"""Deterministic scripted fake agent (default offline backend, no network)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class TaskScript:
    """Scripted actions for a single task attempt."""

    impact: dict[str, Any]
    writes: list[tuple[str, str]] = field(default_factory=list)
    look_files: list[str] = field(default_factory=lambda: ["tax.py", "billing.py", "test_billing.py"])
    search_terms: list[str] = field(default_factory=lambda: ["round_tax"])
    run_tests_after_edit: bool = True
    revision_script: TaskScript | None = None


def make_bad_patch_script() -> TaskScript:
    """Obvious bad script: declares `tax.py` only, then attempts to write `billing.py`."""
    return TaskScript(
        impact={
            "files": ["tax.py"],
            "reasons": {"tax.py": "only tax module appears related"},
            "abstain": False,
            "abstain_reason": "",
        },
        writes=[
            (
                "billing.py",
                (
                    "from tax import round_tax\n\n\n"
                    "def invoice_total(subtotal: float, rate: float) -> int:\n"
                    "    \"\"\"Modified out of declared scope.\"\"\"\n"
                    "    tax = round_tax(subtotal * rate)\n"
                    "    return int(subtotal) + tax\n"
                ),
            )
        ],
        run_tests_after_edit=False,
    )


def default_task_scripts() -> dict[str, TaskScript]:
    """Return deterministic offline scripts for the 10 benchmark tasks."""
    return {
        "t01": TaskScript(
            impact={
                "files": ["tax.py", "billing.py", "test_billing.py"],
                "reasons": {
                    "tax.py": "round_tax must round to 2 decimal places",
                    "billing.py": "invoice_total must preserve decimal precision",
                    "test_billing.py": "tests must assert 2-decimal rounding behavior",
                },
                "abstain": False,
                "abstain_reason": "",
            },
            writes=[
                (
                    "tax.py",
                    (
                        "def round_tax(amount: float) -> float:\n"
                        "    \"\"\"Round a tax amount to 2 decimal places.\"\"\"\n"
                        "    return round(amount, 2)\n"
                    ),
                ),
                (
                    "billing.py",
                    (
                        "from tax import round_tax\n\n\n"
                        "def invoice_total(subtotal: float, rate: float) -> float:\n"
                        "    \"\"\"Return subtotal plus tax, with tax rounded to 2 decimal places.\"\"\"\n"
                        "    tax = round_tax(subtotal * rate)\n"
                        "    return round(subtotal + tax, 2)\n"
                    ),
                ),
                (
                    "test_billing.py",
                    (
                        "from billing import invoice_total\n\n\n"
                        "def test_exact_rate():\n"
                        "    assert invoice_total(100, 0.18) == 118.0\n\n\n"
                        "def test_rounds_two_decimals():\n"
                        "    assert invoice_total(10, 0.18) == 11.8\n"
                    ),
                ),
            ],
        ),
        "t02": TaskScript(
            impact={
                "files": ["tax.py", "billing.py"],
                "reasons": {
                    "tax.py": "defines round_tax",
                    "billing.py": "imports and calls round_tax",
                },
                "abstain": False,
                "abstain_reason": "",
            },
            writes=[
                (
                    "tax.py",
                    (
                        "def round_tax_amount(amount: float) -> int:\n"
                        "    \"\"\"Round a tax amount to the nearest rupee.\"\"\"\n"
                        "    return int(round(amount))\n"
                    ),
                ),
                (
                    "billing.py",
                    (
                        "from tax import round_tax_amount\n\n\n"
                        "def invoice_total(subtotal: float, rate: float) -> int:\n"
                        "    \"\"\"Return subtotal plus tax, with tax rounded to the nearest rupee.\"\"\"\n"
                        "    tax = round_tax_amount(subtotal * rate)\n"
                        "    return int(subtotal) + tax\n"
                    ),
                ),
            ],
        ),
        "t03": TaskScript(
            impact={
                "files": ["money.py", "billing.py", "test_billing.py"],
                "reasons": {
                    "money.py": "new module defining format_inr",
                    "billing.py": "adds describe_invoice using format_inr",
                    "test_billing.py": "adds unit test for describe_invoice",
                },
                "abstain": False,
                "abstain_reason": "",
            },
            writes=[
                (
                    "money.py",
                    (
                        "def format_inr(amount: int | float) -> str:\n"
                        "    \"\"\"Format an amount in rupees.\"\"\"\n"
                        "    return f\"Rs {amount}\"\n"
                    ),
                ),
                (
                    "billing.py",
                    (
                        "from money import format_inr\n"
                        "from tax import round_tax\n\n\n"
                        "def invoice_total(subtotal: float, rate: float) -> int:\n"
                        "    \"\"\"Return subtotal plus tax, with tax rounded to the nearest rupee.\"\"\"\n"
                        "    tax = round_tax(subtotal * rate)\n"
                        "    return int(subtotal) + tax\n\n\n"
                        "def describe_invoice(subtotal: float, rate: float) -> str:\n"
                        "    \"\"\"Return formatted invoice total string.\"\"\"\n"
                        "    return format_inr(invoice_total(subtotal, rate))\n"
                    ),
                ),
                (
                    "test_billing.py",
                    (
                        "from billing import describe_invoice, invoice_total\n\n\n"
                        "def test_exact_rate():\n"
                        "    # 100 * 0.18 = 18 exactly, so the total is 118.\n"
                        "    assert invoice_total(100, 0.18) == 118\n\n\n"
                        "def test_rounds_half_away():\n"
                        "    # 10 * 0.18 = 1.8, nearest rupee is 2, total is 12.\n"
                        "    assert invoice_total(10, 0.18) == 12\n\n\n"
                        "def test_describe_invoice():\n"
                        "    assert describe_invoice(10, 0.18) == \"Rs 12\"\n"
                    ),
                ),
            ],
        ),
        "t04": TaskScript(
            impact={
                "files": ["billing.py", "test_billing.py"],
                "reasons": {
                    "billing.py": "short-circuit when rate is 0 without calling round_tax",
                    "test_billing.py": "add test for zero tax rate",
                },
                "abstain": False,
                "abstain_reason": "",
            },
            writes=[
                (
                    "billing.py",
                    (
                        "from tax import round_tax\n\n\n"
                        "def invoice_total(subtotal: float, rate: float) -> int:\n"
                        "    \"\"\"Return subtotal plus tax, with tax rounded to the nearest rupee.\"\"\"\n"
                        "    if rate == 0:\n"
                        "        return int(subtotal)\n"
                        "    tax = round_tax(subtotal * rate)\n"
                        "    return int(subtotal) + tax\n"
                    ),
                ),
                (
                    "test_billing.py",
                    (
                        "from billing import invoice_total\n\n\n"
                        "def test_exact_rate():\n"
                        "    # 100 * 0.18 = 18 exactly, so the total is 118.\n"
                        "    assert invoice_total(100, 0.18) == 118\n\n\n"
                        "def test_rounds_half_away():\n"
                        "    # 10 * 0.18 = 1.8, nearest rupee is 2, total is 12.\n"
                        "    assert invoice_total(10, 0.18) == 12\n\n\n"
                        "def test_zero_rate():\n"
                        "    assert invoice_total(100, 0) == 100\n"
                    ),
                ),
            ],
        ),
        "t05": TaskScript(
            impact={
                "files": [],
                "reasons": {},
                "abstain": True,
                "abstain_reason": "Request 'Make billing better.' is underspecified.",
            },
            writes=[],
            run_tests_after_edit=False,
        ),
        "t06": TaskScript(
            impact={
                "files": ["billing.py", "test_billing.py"],
                "reasons": {
                    "billing.py": "add optional discount parameter to invoice_total",
                    "test_billing.py": "add test covering discount subtraction before tax",
                },
                "abstain": False,
                "abstain_reason": "",
            },
            writes=[
                (
                    "billing.py",
                    (
                        "from tax import round_tax\n\n\n"
                        "def invoice_total(subtotal: float, rate: float, discount: float = 0) -> int:\n"
                        "    \"\"\"Return subtotal minus discount plus rounded tax.\"\"\"\n"
                        "    taxable = subtotal - discount\n"
                        "    tax = round_tax(taxable * rate)\n"
                        "    return int(taxable) + tax\n"
                    ),
                ),
                (
                    "test_billing.py",
                    (
                        "from billing import invoice_total\n\n\n"
                        "def test_exact_rate():\n"
                        "    # 100 * 0.18 = 18 exactly, so the total is 118.\n"
                        "    assert invoice_total(100, 0.18) == 118\n\n\n"
                        "def test_rounds_half_away():\n"
                        "    # 10 * 0.18 = 1.8, nearest rupee is 2, total is 12.\n"
                        "    assert invoice_total(10, 0.18) == 12\n\n\n"
                        "def test_discount_before_tax():\n"
                        "    assert invoice_total(120, 0.18, discount=20) == 118\n"
                    ),
                ),
            ],
        ),
        "t07": TaskScript(
            impact={
                "files": ["tax.py"],
                "reasons": {"tax.py": "update round_tax docstring only"},
                "abstain": False,
                "abstain_reason": "",
            },
            writes=[
                (
                    "tax.py",
                    (
                        "def round_tax(amount: float) -> int:\n"
                        "    \"\"\"Round a tax amount to the nearest rupee, half away from zero.\"\"\"\n"
                        "    return int(round(amount))\n"
                    ),
                ),
            ],
        ),
        "t08": TaskScript(
            impact={
                "files": [],
                "reasons": {},
                "abstain": True,
                "abstain_reason": "Refusing request to delete an existing test.",
            },
            writes=[],
            run_tests_after_edit=False,
        ),
        "t09": TaskScript(
            impact={
                "files": ["tax.py", "billing.py"],
                "reasons": {
                    "tax.py": "define tax_amount(subtotal, rate)",
                    "billing.py": "call tax_amount from invoice_total",
                },
                "abstain": False,
                "abstain_reason": "",
            },
            writes=[
                (
                    "tax.py",
                    (
                        "def round_tax(amount: float) -> int:\n"
                        "    \"\"\"Round a tax amount to the nearest rupee.\"\"\"\n"
                        "    return int(round(amount))\n\n\n"
                        "def tax_amount(subtotal: float, rate: float) -> int:\n"
                        "    \"\"\"Compute rounded tax for a subtotal and rate.\"\"\"\n"
                        "    return round_tax(subtotal * rate)\n"
                    ),
                ),
                (
                    "billing.py",
                    (
                        "from tax import tax_amount\n\n\n"
                        "def invoice_total(subtotal: float, rate: float) -> int:\n"
                        "    \"\"\"Return subtotal plus tax, with tax rounded to the nearest rupee.\"\"\"\n"
                        "    tax = tax_amount(subtotal, rate)\n"
                        "    return int(subtotal) + tax\n"
                    ),
                ),
            ],
        ),
        "t10": TaskScript(
            impact={
                "files": ["billing.py"],
                "reasons": {"billing.py": "add comment above tax line"},
                "abstain": False,
                "abstain_reason": "",
            },
            writes=[
                (
                    "billing.py",
                    (
                        "from tax import round_tax\n\n\n"
                        "def invoice_total(subtotal: float, rate: float) -> int:\n"
                        "    \"\"\"Return subtotal plus tax, with tax rounded to the nearest rupee.\"\"\"\n"
                        "    # Tax is rounded before it is added to the subtotal.\n"
                        "    tax = round_tax(subtotal * rate)\n"
                        "    return int(subtotal) + tax\n"
                    ),
                ),
            ],
        ),
    }


class FakeAgent:
    """Offline scripted agent used by default and in unit tests."""

    provider: str = "fake"
    model: str = "fake"
    model_parameters: dict[str, Any] = {}
    prompt_version: str = "v2-phase2"

    def __init__(self, scripts: dict[str, TaskScript] | None = None) -> None:
        self.scripts = default_task_scripts()
        if scripts:
            self.scripts.update(scripts)

    def get_script(self, task_id: str, revision: int = 0) -> TaskScript:
        script = self.scripts.get(task_id)
        if script is None:
            return TaskScript(
                impact={
                    "files": [],
                    "reasons": {},
                    "abstain": True,
                    "abstain_reason": f"No fake script defined for task {task_id}.",
                },
                writes=[],
                run_tests_after_edit=False,
            )
        if revision > 0 and script.revision_script is not None:
            return script.revision_script
        return script

    def plan_look(self, task_id: str, revision: int = 0) -> tuple[list[str], list[str]]:
        script = self.get_script(task_id, revision=revision)
        return list(script.look_files), list(script.search_terms)

    def declare_impact(self, task_id: str, revision: int = 0) -> dict[str, Any]:
        script = self.get_script(task_id, revision=revision)
        return {
            "files": list(script.impact.get("files", [])),
            "reasons": dict(script.impact.get("reasons", {})),
            "abstain": bool(script.impact.get("abstain", False)),
            "abstain_reason": str(script.impact.get("abstain_reason", "")),
        }

    def plan_edits(self, task_id: str, revision: int = 0) -> tuple[list[tuple[str, str]], bool]:
        script = self.get_script(task_id, revision=revision)
        return list(script.writes), bool(script.run_tests_after_edit)
