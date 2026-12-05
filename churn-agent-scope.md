# Churn Agent — Ezzeldeen's part: scope, tasks, and done-criteria

Repo: `https://github.com/BeshoySaeed1/churn-agent` (main `a11e4f1`)

## 1. Project and role

The brief asks for an agent with three independent tools (ML churn prediction, RAG policy search, Neo4j graph), orchestrated by a LangGraph loop capped at 5 iterations, driving a real LLM, and answering with evidence.

My part: **the LLM client and the agent loop.**

## 2. Current state (verified against the code)

- The real LLM path in `llm.py` has **never** run against an API.
- Every `17/17` result in `logs/test_logs.txt` came from `OfflineLLM`, not a model.
- A missing `LLM_API_KEY` silently returns `OfflineLLM` with no warning.
- No retry, no backoff, no runtime fallback to the planner.
- No test covers the LLM path.

## 3. In scope: nine tasks, in this order

### Task 1 — Run the real path with a real key
- Where: `llm.py:35-50` (`OpenAICompatibleLLM.decide`)
- Change: none. This is a run, not an edit.
- Why: the path has never executed against an API.
- Proof: `logs/session_log.jsonl` shows the model's raw output for the five README scenarios.

### Task 2 — Fail loudly when the key is missing
- Where: `llm.py:183-184` (`get_llm`)
- Change: raise a clear error, or print an explicit warning, unless `ALLOW_OFFLINE=true`.
- Why: a typo in the env var currently produces a fake demo with no error.
- Proof: running without a key produces a visible message, not a silent planner run.

### Task 3 — Normalize tool arguments before the call
- Where: `agent.py:76-86` (`tool_node`) or the `TOOLS` lambdas at `agent.py:32-36`
- Change: trim and case-match to the allowed values, and convert numeric strings to numbers.
- Why: `predict_churn` accepts only `Month-to-month | One year | Two year`; `month-to-month` is rejected.
- Proof: a lowercase contract value passes validation.

### Task 4 — Tolerant JSON parsing plus one retry
- Where: `llm.py:35-50`
- Change: strip code fences, take the first `{` to the last `}`, and retry once with "return only the JSON object".
- Why: models wrap JSON in fences or prose, and one bad reply kills the run.
- Proof: a mocked response with fences parses and the run continues.

### Task 5 — Runtime fallback to the planner
- Where: `agent.py:42-74` (`llm_node`)
- Change: catch the LLM error, log it, and continue the run on `OfflineLLM`.
- Why: today any HTTP error ends the run with `status = error`.
- Proof: cutting the network mid-run still produces an answer plus a log line.

### Task 6 — Tests: mocked HTTP plus one real smoke test
- Where: the repo's existing test setup
- Change: cover valid JSON, broken JSON, 429, unknown tool, and 5 iterations exhausted. One real smoke test that is skipped when no key is set.
- Why: every current test runs on the planner, so nothing protects the model path.
- Proof: the suite passes offline.

### Task 7 — Tracing per iteration
- Where: `state["log"]`, `print_log` (`agent.py:122-138`), `cli.py:29-31`
- Change: add timestamp, `latency_ms`, model name, and the raw response to each entry.
- Why: the log proves what the model actually said, which is what you defend in the discussion.
- Proof: `session_log.jsonl` carries all four fields.

### Task 8 — Guard against a repeated failing call
- Where: `route` (`agent.py:88-95`) or `tool_node`
- Change: if the same tool with the same arguments returns the same error twice, block it and tell the model.
- Why: the model can burn all 5 iterations on the same mistake.
- Proof: the log shows a blocked repeat and the run still reaches an answer.

### Task 9 — Final-answer grounding check
- Where: the `final` branch in `llm_node` (`agent.py:42-74`)
- Change: every number in the final answer must appear in a tool result; flag the ones that do not.
- Why: the brief asks for evidence-backed answers.
- Proof: a fabricated number is flagged instead of shipped.

## 4. Out of scope (do NOT)

- No new tools, no new dependencies, no new framework.
- No UI work, no schema or database changes.
- No provider abstraction, no streaming, no embeddings changes.
- Do not change `MAX_ITERATIONS = 5` (`config.py:18`).
- Do not change the JSON action contract (`call_tool | ask_user | final`, `llm.py:22-25`).
- Do not touch other members' parts: ML tool logic, RAG corpus, Neo4j build, UI, README ownership.
- Do not remove `OfflineLLM`. It is the safety net.

## 5. Acceptance criteria

- The five README scenarios pass with a real model.
- Every number in an answer is traceable to a tool result.
- The log shows each iteration with the raw model output.
- A missing key fails loudly.

## 6. Ready prompt (paste into the coding tool)

```
ROLE: You are helping one team member on a university DS project.
REPO: https://github.com/BeshoySaeed1/churn-agent (main a11e4f1)
PROJECT: an agent with 3 independent tools (ML churn prediction, RAG policy search, Neo4j graph), orchestrated by a LangGraph loop capped at 5 iterations, driving a real LLM and answering with evidence.

SCOPE: make the real-LLM path (llm.py, agent.py) work and be trustworthy. Facts: it has never run against an API; all 17/17 results came from OfflineLLM; a missing LLM_API_KEY silently returns OfflineLLM; no retry, no runtime fallback, no LLM tests.

DO EXACTLY THESE NINE TASKS, IN ORDER, NOTHING ELSE:
1. Run the real path with a real key on the 5 README scenarios.
2. get_llm() (llm.py:183-184): loud warning if the key is missing.
3. tool_node (agent.py:76-86): normalize tool arguments before the call (predict_churn has strict Contract strings).
4. OpenAICompatibleLLM.decide() (llm.py:35-50): tolerant JSON parsing plus ONE retry.
5. llm_node (agent.py:42-74): on LLM error, fall back to OfflineLLM.decide() (llm.py:89-135) and log it.
6. Tests: mocked HTTP tests plus ONE real smoke test (skipped when no key). Use the repo's existing test setup.
7. Tracing: per call timestamp, latency, model name, raw response, in state["log"] (print_log agent.py:122-138, cli.py:29-31 writes logs/session_log.jsonl).
8. Guard against repeating the same failing tool call (route agent.py:88-95 / tool_node).
9. Final-answer grounding check: every number in a final answer must appear in a tool result.

HARD CONSTRAINTS (do NOT):
- add new tools, new dependencies, or a new framework
- do UI work, or schema/database changes
- add a provider abstraction, streaming, or embeddings changes
- change MAX_ITERATIONS=5 (config.py:18) or the JSON action contract (call_tool | ask_user | final, llm.py:22-25)
- touch ML tool logic, RAG corpus, Neo4j build, UI, README
- remove OfflineLLM: it is the safety net

ACCEPTANCE:
- the 5 README scenarios pass with a real model
- every number in an answer is traceable to a tool result
- the log shows each iteration with the raw model output
- a missing key fails loudly

PROCESS: before each task, state the file and lines you will change. Keep diffs minimal. If anything seems to need work outside this list, STOP and ask me before doing it.
```

## 7. Prompt to make the tool show its output when it finishes

Paste this after the task list, or at the end of the run:

```
WHEN YOU FINISH, print exactly this report and nothing else:

1. FILES CHANGED
   output of `git diff --stat` for this work only

2. RUN EVIDENCE
   the full console output of one real scenario run, showing:
   - the model name that was used
   - each iteration: iteration number, action, tool name, arguments
   - each tool result
   - the final answer
   - the grounding line

3. TEST EVIDENCE
   the test command you ran and its summary line (passed/failed counts)

4. WHAT YOU DID NOT DO
   any item from the task list you skipped, and why

5. STILL UNVERIFIED
   anything you could not prove without a real key, network, Neo4j, or Chroma

Rules for the report:
- do not summarise the output, paste it
- do not claim a scenario passed unless the run above shows it
- if a task failed, say which one and show the error
```

## 8. Run commands

```bash
export LLM_API_KEY="<your Groq key>"
export LLM_BASE_URL="https://api.groq.com/openai/v1"
export LLM_MODEL="llama-3.3-70b-versatile"

python cli.py   # see the README for the input format
```

Notes:
- The graph tool needs `NEO4J_*`; without them it returns `{"error": ...}` instead of crashing.
- The Chroma index and the ML model are committed under `artifacts/`.
