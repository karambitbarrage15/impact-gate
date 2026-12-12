"""Offline mocked tests and optional live tests for OpenRouter integration."""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import httpx
import openai
import pytest

from impact_gate.graph import resolve_agent
from impact_gate.openrouter_agent import (
    MalformedModelResponseError,
    OpenRouterAPIError,
    OpenRouterAgent,
    OpenRouterConfigError,
    extract_json_object,
    redact_secrets,
    validate_impact_declaration,
)
from impact_gate.runner import load_tasks, run_task

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TOY_REPO = PROJECT_ROOT / "toy_repo"
TASKS_JSON = PROJECT_ROOT / "tasks.json"


def _make_fake_response(content: str = "", tool_calls: list[dict] | None = None) -> SimpleNamespace:
    tc_objs = []
    for idx, tc in enumerate(tool_calls or []):
        tc_objs.append(
            SimpleNamespace(
                id=tc.get("id", f"call_{idx}"),
                function=SimpleNamespace(
                    name=tc["name"],
                    arguments=json.dumps(tc.get("arguments", {}))
                    if not isinstance(tc.get("arguments"), str)
                    else tc["arguments"],
                ),
            )
        )
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content, tool_calls=tc_objs))])


class _ScriptedOpenAIClient:
    """Minimal mock of `openai.OpenAI` returning queued responses."""

    def __init__(self, responses: list[Any]) -> None:
        self._responses = list(responses)
        self.calls: list[dict] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def test_openrouter_configuration_and_secret_redaction(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("IMPACT_GATE_MODEL", raising=False)
    monkeypatch.setenv("IMPACT_GATE_MODE", "fake")

    fake = resolve_agent()
    assert fake.provider == "fake"

    monkeypatch.setenv("IMPACT_GATE_MODE", "live")
    with pytest.raises(OpenRouterConfigError, match="OPENROUTER_API_KEY"):
        resolve_agent()

    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-v1-secret-test-token")
    with pytest.raises(OpenRouterConfigError, match="IMPACT_GATE_MODEL"):
        resolve_agent()

    monkeypatch.setenv("IMPACT_GATE_MODEL", "vendor/test-model:free")
    agent = resolve_agent()
    assert isinstance(agent, OpenRouterAgent)
    assert agent.model == "vendor/test-model:free"

    redacted = redact_secrets("Auth failed for sk-or-v1-secret-test-token", "sk-or-v1-secret-test-token")
    assert "sk-or-v1-secret-test-token" not in redacted


def test_malformed_model_responses_raise_clean_error() -> None:
    with pytest.raises(MalformedModelResponseError):
        extract_json_object("")

    with pytest.raises(MalformedModelResponseError):
        extract_json_object("not json at all")

    with pytest.raises(MalformedModelResponseError):
        validate_impact_declaration({"files": "tax.py", "abstain": False})

    with pytest.raises(MalformedModelResponseError):
        validate_impact_declaration({"files": ["tax.py"], "abstain": "no"})

    client = _ScriptedOpenAIClient([SimpleNamespace(choices=[]), SimpleNamespace(choices=[])])
    agent = OpenRouterAgent(api_key="sk-or-v1-dummy", model="vendor/m", client=client)
    with pytest.raises(MalformedModelResponseError):
        agent.run_declare(request="Edit tax", condition="C", observations="files")

    # Bounded retry on empty response: attempt 0 returns empty content, attempt 1 succeeds without response_format.
    retry_client = _ScriptedOpenAIClient(
        [
            _make_fake_response(content=""),
            _make_fake_response(
                content=json.dumps(
                    {"files": ["tax.py"], "reasons": {"tax.py": "ok"}, "abstain": False, "abstain_reason": ""}
                )
            ),
        ]
    )
    retry_agent = OpenRouterAgent(api_key="sk-or-v1-dummy", model="vendor/m", client=retry_client)
    decl = retry_agent.run_declare(request="Edit tax", condition="C", observations="files")
    assert decl["files"] == ["tax.py"]
    assert "response_format" in retry_client.calls[0]
    assert "response_format" not in retry_client.calls[1]


def test_openrouter_auth_ratelimit_and_timeout_handling() -> None:
    req = httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
    resp_401 = httpx.Response(401, request=req)
    resp_429 = httpx.Response(429, request=req)

    # 401 should fail immediately without leaking key.
    auth_client = _ScriptedOpenAIClient(
        [openai.AuthenticationError("Invalid sk-or-v1-secret", response=resp_401, body=None)]
    )
    agent = OpenRouterAgent(api_key="sk-or-v1-secret", model="vendor/m", client=auth_client, sleep_fn=lambda _: None)
    with pytest.raises(OpenRouterAPIError) as exc_info:
        agent.run_declare(request="Edit", condition="C", observations="")
    assert "sk-or-v1-secret" not in str(exc_info.value)

    # 429 retries up to 3 attempts, then succeeds on 3rd.
    rl_client = _ScriptedOpenAIClient(
        [
            openai.RateLimitError("rate limit", response=resp_429, body=None),
            openai.RateLimitError("rate limit", response=resp_429, body=None),
            _make_fake_response(
                content=json.dumps(
                    {"files": ["tax.py"], "reasons": {"tax.py": "doc"}, "abstain": False, "abstain_reason": ""}
                )
            ),
        ]
    )
    rl_agent = OpenRouterAgent(api_key="sk-or-v1-secret", model="vendor/m", client=rl_client, sleep_fn=lambda _: None)
    decl = rl_agent.run_declare(request="Edit", condition="C", observations="")
    assert decl["files"] == ["tax.py"]
    assert len(rl_client.calls) == 3

    # Timeout retries once then raises OpenRouterAPIError.
    to_client = _ScriptedOpenAIClient(
        [openai.APITimeoutError(request=req), openai.APITimeoutError(request=req)]
    )
    to_agent = OpenRouterAgent(api_key="sk-or-v1-secret", model="vendor/m", client=to_client, sleep_fn=lambda _: None)
    with pytest.raises(OpenRouterAPIError, match="timed out"):
        to_agent.run_declare(request="Edit", condition="C", observations="")


def test_mocked_openrouter_full_graph_tool_calling_and_traces(tmp_path: Path) -> None:
    tasks = load_tasks(TASKS_JSON)
    t07 = next(t for t in tasks if t["id"] == "t07")

    updated_tax = (
        "def round_tax(amount: float) -> int:\n"
        "    \"\"\"Round a tax amount to the nearest rupee, half away from zero.\"\"\"\n"
        "    return int(round(amount))\n"
    )

    client = _ScriptedOpenAIClient(
        [
            # Look turn 1: list_files + read_file
            _make_fake_response(
                tool_calls=[
                    {"id": "tc1", "name": "list_files", "arguments": {}},
                    {"id": "tc2", "name": "read_file", "arguments": {"path": "tax.py"}},
                ]
            ),
            # Look turn 2: stop look
            _make_fake_response(content="Read tax.py."),
            # Declare turn: structured JSON
            _make_fake_response(
                content=json.dumps(
                    {
                        "files": ["tax.py"],
                        "reasons": {"tax.py": "docstring update requested"},
                        "abstain": False,
                        "abstain_reason": "",
                    }
                )
            ),
            # Edit turn 1: write_file + run_tests
            _make_fake_response(
                tool_calls=[
                    {"id": "tc3", "name": "write_file", "arguments": {"path": "tax.py", "content": updated_tax}},
                    {"id": "tc4", "name": "run_tests", "arguments": {}},
                ]
            ),
            # Edit turn 2: finish
            _make_fake_response(content="Updated docstring and tests passed."),
        ]
    )

    agent = OpenRouterAgent(api_key="sk-or-v1-secret", model="vendor/mock-model:free", client=client)
    rec = run_task(t07, "C", toy_repo_path=TOY_REPO, agent=agent, work_dir=tmp_path / "live_mock")

    assert rec["provider"] == "openrouter"
    assert rec["model"] == "vendor/mock-model:free"
    assert rec["prompt_version"] == "v2-phase2"
    assert rec["declared_files"] == ["tax.py"]
    assert rec["diff_files"] == ["tax.py"]
    assert rec["gate_passed"] is True
    assert rec["abstained"] is False
    assert rec["impact_f1"] == 1.0
    assert rec["declared_scope_compliant"] is True
    assert rec["gold_scope_compliant"] is True
    assert rec["task_passed"] is True
    assert rec["duration_seconds"] >= 0.0
    assert len(rec["tool_calls"]) == 4


@pytest.mark.skipif(
    os.environ.get("RUN_LIVE_OPENROUTER_TESTS") != "1" or not os.environ.get("OPENROUTER_API_KEY"),
    reason="Optional live OpenRouter test skipped unless RUN_LIVE_OPENROUTER_TESTS=1 and OPENROUTER_API_KEY is set.",
)
def test_optional_live_openrouter_smoke(tmp_path: Path) -> None:
    if not os.environ.get("IMPACT_GATE_MODEL"):
        pytest.skip("IMPACT_GATE_MODEL must be configured for live OpenRouter smoke test.")
    tasks = load_tasks(TASKS_JSON)
    t07 = next(t for t in tasks if t["id"] == "t07")
    rec = run_task(t07, "C", toy_repo_path=TOY_REPO, mode="live", work_dir=tmp_path / "live_smoke")
    assert rec["provider"] == "openrouter"
    assert rec["model"] == os.environ["IMPACT_GATE_MODEL"]
