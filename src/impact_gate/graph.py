"""LangGraph workflow for Look -> Declare -> Edit -> Stop (A skips Declare)."""

from __future__ import annotations

import os
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from impact_gate.fake_agent import FakeAgent
from impact_gate.repo_tools import RepoToolError, RepoToolbox, UndeclaredWriteError

MAX_TOOL_CALLS = 12


class AgentState(TypedDict, total=False):
    """State passed through the Impact Gate LangGraph."""

    task_id: str
    request: str
    condition: str
    revision: int
    gate_feedback: str
    tool_calls: list[dict[str, Any]]
    tool_call_count: int
    impact_list: dict[str, Any]
    write_errors: list[str]
    abstained_in_declare: bool


def resolve_agent(agent: FakeAgent | None = None, model_name: str | None = None) -> FakeAgent:
    """Return the active agent backend (`IMPACT_GATE_MODEL` defaults to `fake`)."""
    if agent is not None:
        return agent
    selected = (model_name or os.environ.get("IMPACT_GATE_MODEL", "fake")).strip() or "fake"
    if selected.lower() == "fake":
        return FakeAgent()
    raise NotImplementedError(
        f"Live model '{selected}' is not wired in this offline benchmark; "
        "set IMPACT_GATE_MODEL=fake to run the reproducible fake-agent baseline."
    )


def build_agent_graph(toolbox: RepoToolbox, agent: FakeAgent):
    """Build one LangGraph for Look -> (Declare) -> Edit -> Stop with a 12-tool-call cap."""

    def _can_call_tool(state: AgentState) -> bool:
        return state.get("tool_call_count", 0) < MAX_TOOL_CALLS

    def look_node(state: AgentState) -> dict[str, Any]:
        calls = list(state.get("tool_calls", []))
        count = state.get("tool_call_count", 0)

        if count < MAX_TOOL_CALLS:
            files = toolbox.list_files()
            calls.append({"tool": "list_files", "args": {}, "ok": True, "result_count": len(files)})
            count += 1

        look_files, search_terms = agent.plan_look(
            state["task_id"], revision=state.get("revision", 0)
        )
        for rel in look_files:
            if count >= MAX_TOOL_CALLS:
                break
            content = toolbox.read_file(rel)
            calls.append(
                {
                    "tool": "read_file",
                    "args": {"path": rel},
                    "ok": not content.startswith("Error:"),
                }
            )
            count += 1

        for term in search_terms:
            if count >= MAX_TOOL_CALLS:
                break
            try:
                hits = toolbox.search(term)
                calls.append(
                    {"tool": "search", "args": {"text": term}, "ok": True, "hits": len(hits)}
                )
            except RepoToolError as exc:
                calls.append(
                    {"tool": "search", "args": {"text": term}, "ok": False, "error": str(exc)}
                )
            count += 1

        return {"tool_calls": calls, "tool_call_count": count}

    def route_after_look(state: AgentState) -> str:
        if state["condition"] == "A":
            return "edit"
        return "declare"

    def declare_node(state: AgentState) -> dict[str, Any]:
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

        writes, should_run_tests = agent.plan_edits(
            state["task_id"], revision=state.get("revision", 0)
        )
        for rel_path, content in writes:
            if count >= MAX_TOOL_CALLS:
                write_errors.append(f"Tool call limit ({MAX_TOOL_CALLS}) reached before writing {rel_path}.")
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
