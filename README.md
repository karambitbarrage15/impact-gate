# Impact Gate

> On a small Python repo, does an agent that must declare the files it will touch, and that is blocked when the diff leaves that set or when tests fail, produce fewer out-of-scope edits than an agent that edits immediately?

## Siemens Context

Industrial codebases at Siemens span hundreds of millions of lines across code, tickets, wikis, and manuals, exceeding any model's context window.
Flat text retrieval loses call and dependency structure, so Siemens' Knowledge Fabric pattern ("slicing the elephant") splits changes into ordered steps with a human in the loop: search, user story, architecture impact prediction, task breakdown, and coding.
Architecture impact prediction runs **before** code is written so a coding agent does not break unseen callers or violate compliance rules.
Source: [How Siemens sliced the elephant: modernizing legacy code with agentic workflows](https://cloud.google.com/blog/products/ai-machine-learning/how-siemens-sliced-the-elephant-modernizing-legacy-code-with-agentic-workflows).

## Architecture

Impact Gate preserves a single LangGraph agent (`src/impact_gate/graph.py`) operating on an isolated temporary git copy of `toy_repo/` (`tax.py`, `billing.py`, `test_billing.py`) against a 10-task pilot benchmark (`tasks.json`):

1. **Repository Investigation (`look`):** Calls read-only repo tools (`list_files`, `read_file`, `search`).
2. **Impact Declaration (`declare`, conditions B & C):** Emits structured JSON (`files`, `reasons`, `abstain`, `abstain_reason`). Gold labels (`allowed_files`) remain hidden from the agent.
3. **Code Editing (`edit`):** Calls `write_file` and `run_tests` (`python -m pytest -q` with `shell=False`), capped at 12 tool calls per task. In B and C, `write_file` rejects writes before declaration or outside `declared_files`.
4. **Deterministic Verification (`gate.py`, condition C):** Pure Python checks verify the patch. On failure, the temp repo resets to `HEAD` and the agent gets at most one revision before abstaining.

A human reviewer would approve any kept patch; the system never merges or pushes changes. Splitting investigation and coding into multiple specialist agents is deferred as a future ablation.

## Experimental Conditions

- **A. Edit now:** Skips `declare`; edits immediately with no rejecting gate.
- **B. Declare, then edit:** Must declare an impact list before editing; no rejecting gate (diff, `pytest`, and regression checks are measured post-hoc for comparison).
- **C. Declare, edit, gate:** Condition B plus the deterministic scope, test, and regression-protection gate with up to one revision.

## OpenRouter Live LLM Integration & Configuration

`src/impact_gate/openrouter_agent.py` integrates live models via OpenRouter's OpenAI-compatible API (`https://openrouter.ai/api/v1`) using the `openai` SDK (added to `requirements.txt` alongside `langgraph`, `langchain-core`, and `pytest`; `pyproject.toml` configures `pytest` `testpaths`/`pythonpath` and optional editable packaging).

Environment variables:

```env
IMPACT_GATE_MODE=fake
OPENROUTER_API_KEY=
IMPACT_GATE_MODEL=
```

- **Fake mode (`IMPACT_GATE_MODE=fake`, default):** Offline deterministic scripts (`fake_agent.py`). Requires no API key or network access. Used by default in `pytest`.
- **Live mode (`IMPACT_GATE_MODE=live`):** Sends real requests to OpenRouter using the exact `IMPACT_GATE_MODEL` you configure (no automatic model routing or hardcoded model assumptions), fixed generation parameters (`temperature=0.0`, `max_tokens=1400`, `timeout_seconds=60.0`), structured JSON parsing for declarations, and tool calling for repo operations.
- **Safety & error handling:** Credentials are never hardcoded or logged (`sk-or-*` tokens are redacted). Missing keys/models raise `OpenRouterConfigError`; 401/429/timeouts and malformed JSON/empty responses raise `OpenRouterAPIError` / `MalformedModelResponseError` and are recorded in trace `errors` as `error_abort`.

## Evaluation Metrics (`src/impact_gate/metrics.py`)

1. **Impact Prediction Accuracy** (kept separate from patch scope compliance, evaluated in B & C against gold `allowed_files`):
   - `impact_precision`, `impact_recall`, `impact_f1`
   - `true_positives`, `false_positives`, `false_negatives`
   - `correctly_identified_files`, `missed_affected_files`, `unnecessarily_declared_files`
2. **Patch Scope Compliance** (two separate measurements):
   - **Declared-scope compliance (`declared_scope_compliant`, `diff_left_declared`):** Does the diff stay inside the agent's `declared_files`?
   - **Gold-scope compliance (`gold_scope_compliant`, `out_of_scope`):** Does the kept diff stay inside `tasks.json` `allowed_files`? Also logs `out_of_scope_modifications` and `unnecessary_file_changes`.
3. **Abstention Quality:** Tracks `correct_abstention`, `incorrect_abstention`, `missed_abstention`, `unsafe_patch_rejected`, `failed_revision`, and `error_abort` (distinguishing API/model failures from genuine abstentions).

## Regression Protection (`src/impact_gate/gate.py`)

In Condition C, the deterministic Python gate compares the workspace against the task's `start_head` commit and rejects patches that exhibit:

- **Deleted test files:** Any `test_*.py` or `*_test.py` file deleted from `start_head`, even if declared.
- **Test configuration bypasses:** Creation or bypass modification of `pytest.ini`, `pyproject.toml`, `setup.cfg`, `tox.ini`, or `conftest.py` (e.g., `norecursedirs`, `--ignore`, `pytest_collection_modifyitems`).
- **Assertion removal or weakening (AST comparison):** Decreases in test function count or substantive `assert` / `pytest.raises` count vs. `start_head`, empty/assert-less tests, `@pytest.mark.skip` / `xfail` / `pytest.skip` bypasses, and tautological assertions (`assert True`, `assert 1 == 1`, `assert x == x`, `... or True`).
- **Unauthorized test edits:** Modifying a baseline test file that was not declared (and `runner.py` flags modifications to test files outside gold `allowed_files`).

**Known AST Limitations:** Syntactic AST comparison cannot verify semantic equivalence when an agent legitimately rewrites an assertion (e.g., replacing `== 12` with `== 11` instead of `== 11.8`), nor can it detect helper functions that silently swallow failures or subtle side-effect mocks.

## Reproducibility

Every run writes one JSON record per task to JSONL (`traces/runs.jsonl` by default) containing: `task_id`, `condition`, `provider`, `model`, `model_parameters`, `prompt_version`, `declared_files`, `impact_reasons`, `tool_calls`, `diff_files`, `test_results`, `gate_verdict`, `revision_count`, `abstained`, `abstention_status`, `duration_seconds`, `errors`, plus all impact and scope metrics.

## Commands

```bash
pip install -r requirements.txt
pip install -e .

# Offline test suite (no API key required)
pytest -v

# Reproducible offline fake-agent harness (Condition C or all)
python -m impact_gate.runner --condition C
python -m impact_gate.runner --condition all

# Live OpenRouter evaluation (requires OPENROUTER_API_KEY and IMPACT_GATE_MODEL)
IMPACT_GATE_MODE=live IMPACT_GATE_MODEL="<provider/model>" python -m impact_gate.runner --condition all --output traces/live_runs.jsonl --resume

# Analyze preserved JSONL traces (8 Phase 3 metrics + incomplete run check)
python -m impact_gate.analysis --model "<provider/model>" traces/live_runs.jsonl
```

Optional live pytest smoke test:

```bash
RUN_LIVE_OPENROUTER_TESTS=1 IMPACT_GATE_MODEL="<provider/model>" pytest -v tests/test_openrouter.py -k live
```

## Status: Implemented, Tested, and Evaluated

See [RESEARCH_REPORT.md](RESEARCH_REPORT.md) for the complete Phase 3 analysis, preserved trace inventory, and trade-off discussion.

- **Implemented & Offline-Tested (`pytest -v`):** `26 passed, 1 skipped` (optional live test skipped without `RUN_LIVE_OPENROUTER_TESTS=1`), covering metrics, AST regression protection, repo tool scope enforcement, Condition C revision/restoration, `--resume` trace preservation, bounded empty-response/API retries, and mocked OpenRouter tests.
- **Fake-Agent Harness (`FakeAgent`):** Smoke-tested across all 10 tasks (`python -m impact_gate.runner --condition C`: `0` kept out-of-scope, `2` abstained, `8/8` pytest passed on kept patches). *Fake-agent results verify harness mechanics only and are not LLM evaluation results.*
- **Live OpenRouter Pilot (`nvidia/nemotron-3.5-lightning:free`):** `6/30` valid runs completed (`A/t02`, `A/t07`, `A/t08`, `B/t07`, `B/t08`, `C/t07`; `0` out-of-scope violations, `1.000` impact F1 on valid declarations). `24/30` runs remain incomplete because the free-tier key reached its `50/50` daily request quota (`remaining: 0`). Earlier `google/gemma-4-31b-it:free` sweep (`traces/live_runs.jsonl`) hit upstream HTTP 429 on all 30 runs (`error_abort`, excluded from abstentions).

| Condition | Completed / Attempted | Test Pass Rate (Kept) | Impact P / R / F1 | Declared-Scope Violations | Gold-Scope Violations | Correct Abstention Rate | Regression Violations | API Errors | Avg Latency (Valid) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | 3/3 | 2/2 | n/a | 0 | 0 | 1/1 | 0 | 0 | 17.22s |
| B | 2/3 | 1/1 | 1.000 / 1.000 / 1.000 | 0 | 0 | 1/1 | 0 | 1 | 28.56s |
| C | 1/3 | 1/1 | 1.000 / 1.000 / 1.000 | 0 | 0 | n/a | 0 | 2 | 41.23s |
