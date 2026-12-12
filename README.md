# Impact Gate

> On a small Python repo, does an agent that must declare the files it will touch, and that is blocked when the diff leaves that set or when tests fail, produce fewer out-of-scope edits than an agent that edits immediately?

## Siemens Context

Industrial codebases at Siemens span hundreds of millions of lines across code, tickets, wikis, and manuals, far beyond a model's context window.
Flat text retrieval loses call and dependency structure, so Siemens' Knowledge Fabric pattern ("slicing the elephant") splits changes into ordered steps with a human in the loop: search, user story, architecture impact prediction, task breakdown, and finally coding.
Architecture impact prediction happens **before** code is written so a coding agent does not break unseen callers or violate compliance rules.
Source: [How Siemens sliced the elephant: modernizing legacy code with agentic workflows](https://cloud.google.com/blog/products/ai-machine-learning/how-siemens-sliced-the-elephant-modernizing-legacy-code-with-agentic-workflows).

## How Impact Gate Works

This project is a small, measurable version of that pattern on a tiny 3-file Python repository (`toy_repo/`: `tax.py`, `billing.py`, `test_billing.py`) and 10 pre-labeled tasks (`tasks.json`):

1. **Look:** One LangGraph agent explores the temp copy of `toy_repo` (`list_files`, `read_file`, `search`).
2. **Declare:** In conditions B and C, the agent emits an impact list (files + reasons, or `abstain: true`).
3. **Edit:** The agent edits only inside the declared file set (tool calls capped at 12 per task).
4. **Gate (Condition C only):** Deterministic Python checks that (a) the git diff + untracked files stay inside the declared files, (b) `python -m pytest -q` exits 0, (c) no existing `test_*` file is deleted, and (d) declared paths stay inside the repo. On failure, the repo resets and the agent gets one revision before abstaining.

A human reviewer would approve any kept patch; this code never merges or pushes changes. Splitting search and coding into two separate agents is a planned later ablation, not part of this single-agent version.

## Experimental Conditions & Metrics

- **A. Edit now:** Skips `Declare`; edits immediately with no gate.
- **B. Declare, then edit:** Must declare an impact list before editing; no blocking gate (diff and `pytest` are measured afterward for comparison only).
- **C. Declare, edit, gate:** Condition B plus the deterministic file-set and `pytest` gate with at most one revision.

Two distinct file-set numbers are logged to `traces/runs.jsonl` for every task:

1. **Out-of-scope vs. gold `allowed_files` (`out_of_scope`):** Whether any file in the kept diff is outside the pre-labeled answer key in `tasks.json`.
2. **Diff vs. agent's `declared_files` (`diff_left_declared`):** Whether the diff escaped the files the agent itself declared (plus `write_errors` if an undeclared write was attempted).

## Quickstart

```bash
pip install -r requirements.txt
pip install -e .   # optional; pytest also works directly via pyproject.toml pythonpath
pytest
python -m impact_gate.runner --condition C
```

Dependencies beyond `requirements.txt`: `pyproject.toml` configures `pytest` `testpaths`/`pythonpath` and optional `setuptools` editable packaging so `python -m impact_gate.runner` resolves `src/impact_gate`.

## Evaluation Table (Live Model Run: Not Run Yet)

The offline scripted `fake` agent (`IMPACT_GATE_MODEL=fake`, default) is the reproducible smoke-test baseline so `pytest` and the runner execute with no API key. The live-model path behind `IMPACT_GATE_MODEL` is **not wired or evaluated yet**, so no live-model metrics are claimed below:

| condition | tasks | kept out-of-scope | abstained | pytest passed on kept patches |
| --- | --- | --- | --- | --- |
| A | | | | |
| B | | | | |
| C | | | | |
