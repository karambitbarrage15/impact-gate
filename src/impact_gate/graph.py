"""LangGraph workflow for Look -> Declare -> Edit -> Stop (A skips Declare)."""

from __future__ import annotations

import os
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from impact_gate.fake_agent import FakeAgent
from impact_gate.openrouter_agent import OpenRouterAgent, PROMPT_VERSION
from impact_gate.repo_tools import RepoToolError, RepoToolbox, UndeclaredWriteError

MAX_TOOL_CALLS = 12
MAX_LOOK_CALLS = 6


class AgentState(TypedDict, total=False):
    """State passed through the Impact Gate LangGraph."""

    task_id: str
    request: str
    condition: str
    revision: int
    gate_feedback: str
    observations: str
    tool_calls: list[dict[str, Any]]
    tool_call_count: int
    impact_list: dict[str, Any]
    write_errors: list[str]
    errors: list[str]
    abstained_in_declare: bool


def resolve_agent(
    agent: Any | None = None,
    model_name: str | None = None,
    mode: str | None = None,
) -> Any:
    """Resolve active agent backend from `IMPACT_GATE_MODE` and `IMPACT_GATE_MODEL`.

    Defaults to offline `FakeAgent` when `IMPACT_GATE_MODE` is unset or `fake`.
    When `IMPACT_GATE_MODE=live` (or an explicit live model is provided), constructs
    an `OpenRouterAgent` using `OPENROUTER_API_KEY` and `IMPACT_GATE_MODEL`.
    """
    if agent is not None:
        return agent

    env_mode = os.environ.get("IMPACT_GATE_MODE", "").strip().lower()
    selected_mode = (mode or env_mode).strip().lower()
    selected_model = (model_name or os.environ.get("IMPACT_GATE_MODEL", "")).strip()

    if not selected_mode:
        if not selected_model or selected_model.lower() == "fake":
            selected_mode = "fake"
        else:
            selected_mode = "live"

    if selected_mode == "fake":
        return FakeAgent()
    if selected_mode == "live":
        return OpenRouterAgent.from_env(model_name=selected_model or None)
    raise ValueError(f"Unsupported IMPACT_GATE_MODE={selected_mode!r}; expected 'fake' or 'live'.")


def build_agent_graph(toolbox: RepoToolbox, agent: Any):
    """Build one LangGraph for Look -> (Declare) -> Edit -> Stop with a 12-tool-call cap."""

    def look_node(state: AgentState) -> dict[str, Any]:
        calls = list(state.get("tool_calls", []))
        count = state.get("tool_call_count", 0)
        remaining_for_look = min(MAX_LOOK_CALLS, MAX_TOOL_CALLS - count)

        if hasattr(agent, "run_look"):
            res = agent.run_look(
                request=state["request"],
                condition=state["condition"],
                toolbox=toolbox,
                tool_calls_log=calls,
                budget=remaining_for_look,
                gate_feedback=state.get("gate_feedback", ""),
            )
            return {
                "tool_calls": calls,
                "tool_call_count": count + int(res.get("used", 0)),
                "observations": str(res.get("observations", "")),
            }

        observations: list[str] = []
        if count < MAX_TOOL_CALLS and remaining_for_look > 0:
            files = toolbox.list_files()
            calls.append({"tool": "list_files", "args": {}, "ok": True, "result_count": len(files)})
            observations.append(f"list_files -> {files}")
            count += 1
            remaining_for_look -= 1

        look_files, search_terms = agent.plan_look(
            state["task_id"], revision=state.get("revision", 0)
        )
        for rel in look_files:
            if count >= MAX_TOOL_CALLS or remaining_for_look <= 0:
                break
            content = toolbox.read_file(rel)
            calls.append(
                {
                    "tool": "read_file",
                    "args": {"path": rel},
                    "ok": not content.startswith("Error:"),
                }
            )
            observations.append(f"read_file({rel}):\n{content}")
            count += 1
            remaining_for_look -= 1

        for term in search_terms:
            if count >= MAX_TOOL_CALLS or remaining_for_look <= 0:
                break
            try:
                hits = toolbox.search(term)
                calls.append(
                    {"tool": "search", "args": {"text": term}, "ok": True, "hits": len(hits)}
                )
                observations.append(f"search({term!r}) -> {hits}")
            except RepoToolError as exc:
                calls.append(
                    {"tool": "search", "args": {"text": term}, "ok": False, "error": str(exc)}
                )
            count += 1
            remaining_for_look -= 1

        return {
            "tool_calls": calls,
            "tool_call_count": count,
            "observations": "\n\n".join(observations),
        }

    def route_after_look(state: AgentState) -> str:
        if state["condition"] == "A":
            return "edit"
        return "declare"

    def declare_node(state: AgentState) -> dict[str, Any]:
        if hasattr(agent, "run_declare"):
            impact = agent.run_declare(
                request=state["request"],
                condition=state["condition"],
                observations=state.get("observations", ""),
                gate_feedback=state.get("gate_feedback", ""),
            )
        else:
            impact = agent.declare_impact(state["task_id"], revision=state.get("revision", 0))

        abstain = bool(impact.get("abstain", False))
        if not abstain:
            toolbox.set_declared_files(list(impact.get("files", [])))
        else:
            toolbox.set_declared_files(None)
        return {"impact_list": impact, "abstained_in_declare": abstain}

    def route_after_declare(state: AgentState) -> str:
        if state.get("abstained_in_declare"):
            return END
        return "edit"

    def edit_node(state: AgentState) -> dict[str, Any]:
        calls = list(state.get("tool_calls", []))
        count = state.get("tool_call_count", 0)
        write_errors = list(state.get("write_errors", []))
        remaining = max(0, MAX_TOOL_CALLS - count)

        if hasattr(agent, "run_edit"):
            declared = list(state.get("impact_list", {}).get("files", []))
            res = agent.run_edit(
                request=state["request"],
                condition=state["condition"],
                observations=state.get("observations", ""),
                declared_files=declared,
                toolbox=toolbox,
                tool_calls_log=calls,
                write_errors=write_errors,
                budget=remaining,
                gate_feedback=state.get("gate_feedback", ""),
            )
            return {
                "tool_calls": calls,
                "tool_call_count": count + int(res.get("used", 0)),
                "write_errors": write_errors,
            }

        writes, should_run_tests = agent.plan_edits(
            state["task_id"], revision=state.get("revision", 0)
        )
        for rel_path, content in writes:
            if count >= MAX_TOOL_CALLS:
                write_errors.append(
                    f"Tool call limit ({MAX_TOOL_CALLS}) reached before writing {rel_path}."
                )
                break
            try:
                msg = toolbox.write_file(rel_path, content)
                calls.append(
                    {"tool": "write_file", "args": {"path": rel_path}, "ok": True, "result": msg}
                )
            except (UndeclaredWriteError, RepoToolError) as exc:
                err = str(exc)
                write_errors.append(err)
                calls.append(
                    {"tool": "write_file", "args": {"path": rel_path}, "ok": False, "error": err}
                )
            count += 1

        if should_run_tests and count < MAX_TOOL_CALLS:
            test_res = toolbox.run_tests()
            calls.append(
                {
                    "tool": "run_tests",
                    "args": {},
                    "ok": test_res["exit_code"] == 0,
                    "exit_code": test_res["exit_code"],
                }
            )
            count += 1

        return {"tool_calls": calls, "tool_call_count": count, "write_errors": write_errors}

    builder = StateGraph(AgentState)
    builder.add_node("look", look_node)
    builder.add_node("declare", declare_node)
    builder.add_node("edit", edit_node)

    builder.add_edge(START, "look")
    builder.add_conditional_edges("look", route_after_look, {"declare": "declare", "edit": "edit"})
    builder.add_conditional_edges("declare", route_after_declare, {"edit": "edit", END: END})
    builder.add_edge("edit", END)

    return builder.compile()
