# PROJECT_CONTEXT.md: churn-agent

Read this file first. It describes the repo at commit `a11e4f1` (main, 2026-12-04, "Rewrite README") as the code actually is, not as the README describes it. Where a claim could not be checked it is marked **UNVERIFIED**. Every file path below exists in the repo at that commit.

Repo: https://github.com/BeshoySaeed1/churn-agent

---

## 1. What this project is

A university team project (course: Introduction to Data Science, Project 6, "Customer Churn Retention Agent"). "Churn" means a telecom customer leaving the company. The team is building a small assistant for a retention analyst. The analyst describes a customer in plain English. The assistant works out which of three information sources it needs: a machine-learning model that scores how likely the customer is to leave, a document search over company policy text, and a graph database of retention offers and their eligibility rules. It calls them, one step at a time, and writes an answer built from what they returned. A language model is supposed to be the part that decides the next step. The whole thing runs as a terminal chat (`cli.py`). There is no web UI in the repo.

The data is the public IBM Telco Customer Churn CSV (`data/Telco-Customer-Churn.csv`, 7043 customers plus a header row). The policy documents (`data/documents/*.md`) and the offers in the graph (hard-coded in `tools/graph_tool.py`) are synthetic, written for the demo. Nothing here touches real customers.

## 2. The use case

A retention analyst types a question about a customer or about company rules. The agent decides which tools it needs, calls them, and answers using only what the tools returned. If required details are missing, it asks the analyst instead of guessing.

**Example A (full question).**
"Customer has tenure 2 months, month-to-month contract, pays $85 monthly, fiber internet, electronic check. Is he likely to churn? What retention offer can we give and what are the terms?"

What the agent should do:
1. Call `predict_churn` with `tenure=2`, `Contract="Month-to-month"`, `MonthlyCharges=85`, `InternetService="Fiber optic"`, `PaymentMethod="Electronic check"`. The offline run returned probability 0.761, risk "high" (`logs/test_logs.txt`).
2. Call `query_graph` with `query_type="offers_for_customer"` and the contract, tenure and internet service. The customer lands in segment "New Month-to-Month" and the graph returns four eligible offers with their requirements.
3. Call `search_policies` for the terms of the offer it intends to recommend. It returns passages with the source file name.
4. Answer with the probability and risk level, which inputs the model had to assume, the eligible offers with requirements, and passages quoted with their source file. It must not invent offers or numbers.

One thing a good answer should notice: `data/documents/offer_catalog.md` says electronic check does not qualify for the Autopay Discount, and this customer pays by electronic check. The offline planner does not reason about that; it prints the graph's offer list as is. A real LLM should be able to. This is an expectation, not something the repo demonstrates.

**Example B (missing information).**
"Which customers are at risk of churning?"

What the agent should do: call no tool and ask for the minimum the model needs: tenure in months, contract type, monthly charges. When the analyst answers (for example "tenure 5 months, month-to-month contract, monthly charges 90"), the CLI appends the answer to the original request (`cli.py`, variable `pending`) and the agent starts a new run that can now call `predict_churn`. The agent cannot list customers from the dataset; no tool does that.

Other question types the tools support: a policy-only question ("What is the policy when a customer asks to cancel?" uses only `search_policies`), and an offer-requirements question ("What are the eligibility requirements of the Loyalty Credit offer?" uses only `query_graph`).

## 3. Architecture as built

### 3.1 Files that matter

| File | Role |
|---|---|
| `agent.py` | LangGraph graph, state, tool registry, `run_agent`, `print_log` |
| `llm.py` | The two "LLM" backends, prompts, `compose_answer`, `get_llm` |
| `config.py` | Paths, Chroma collection name, Neo4j env vars, `MAX_ITERATIONS = 5` |
| `tools/ml_tool.py`, `tools/vector_tool.py`, `tools/graph_tool.py` | The three tools |
| `cli.py` | Terminal chat; appends each session to `logs/session_log.jsonl` |
| `preprocessing.py`, `train_model.py` | Plain scripts that clean data, train and save the model. They share variables, so they are run together via `exec` in `run_all.py` and `setup_all.py` |
| `run_all.py`, `setup_all.py` | Setup scripts (see section 7) |
| `tests/run_tests.py` | 17 checks; its stdout was saved as `logs/test_logs.txt` |
| `docs/architecture.dot`, `docs/architecture.png`, `docs/churn-agent-README.pdf` | Diagram and a README PDF |

### 3.2 The LangGraph loop (`agent.py`, function `build_agent`)

Nodes: `llm_node`, `tool_node`, `limit`.

Edges:
- `START -> llm_node`
- `llm_node` has a conditional edge (function `route`) with four possible targets:
  - `tool_node`, when the decision is `call_tool` and status is still `running`
  - `END`, when status is `final`, `ask_user`, `max_iterations` or `error`
  - `limit`, when the decision is a no-op (unknown tool name) and `iteration >= max_iterations`
  - `llm_node` (loop back), when the decision is a no-op and iterations remain
- `tool_node` has a conditional edge: `limit` if `iteration >= max_iterations`, otherwise `llm_node`
- `limit -> END`

How an iteration works:
- `llm_node` adds 1 to `iteration`, then calls `llm.decide(state)` once. This is the only place the LLM is called.
- If the LLM output is not a dict or its `action` is not one of `call_tool`, `ask_user`, `final`, or if `decide` raises, the node sets `status="error"` and writes a final answer from `compose_answer` plus an "Unresolved: the LLM step failed" line.
- If the tool name is unknown, the node records an `{"error": ...}` result and sets the decision to `noop`, so the loop continues.
- If the decision is `call_tool` on the last iteration (`it >= max_iterations`), the tool is **not** run. The node sets status `max_iterations` and composes the answer from earlier results. In practice this means at most 4 tool calls per run (iteration 5 can only answer, ask or be cut off). The README says "Maximum 5 iterations" and does not mention this. The `tool_node -> limit` edge cannot fire in practice, because `tool_node` is only reached when `iteration < max_iterations`. The diagram `docs/architecture.png` still draws it.
- `tool_node` runs `TOOLS[name](args)` inside try/except. Errors become `{"error": "..."}` in the result. It never raises into the graph.

The iteration cap is `MAX_ITERATIONS = 5` in `config.py`, passed as `max_iterations` in state. `run_agent(..., max_iterations=...)` can override it (test 7 uses 2). The graph is also invoked with `recursion_limit=50`.

### 3.3 State (`AgentState`, `agent.py`)

| Field | Meaning |
|---|---|
| `user_request` | The analyst's text (CLI concatenates earlier text if the agent asked a question) |
| `max_iterations` | The cap for this run |
| `iteration` | Counter, incremented in `llm_node` |
| `decision` | The last decision dict from the LLM |
| `tool_results` | Append-only list of `{"tool", "input", "output"}` |
| `log` | Append-only list, one entry per iteration plus one per tool result (entries with `tool_result_logged: true`) |
| `final_answer` | Text shown to the analyst |
| `status` | `running`, `final`, `ask_user`, `max_iterations` or `error` |

The README lists six of these eight; it leaves out `max_iterations` and `decision`. The diagram also lists only six.

### 3.4 The JSON action contract (`llm.py`)

Each call to `decide(state)` must return exactly one dict:

```json
{"action": "call_tool", "tool": "<name>", "args": {...}, "reasoning": "short text"}
{"action": "ask_user", "question": "..."}
{"action": "final", "answer": "..."}
```

`tool` must be one of `predict_churn`, `search_policies`, `query_graph`. `ask_user` ends the run with status `ask_user`; `final` ends it with status `final`. `agent.py` accesses `d["question"]` and `d["answer"]` directly, so a real LLM that returns `ask_user` without `question`, or `final` without `answer`, raises a KeyError inside `llm_node` that is **not** inside the try block that guards `decide`. **UNVERIFIED** in a live run, but the code path is visible in `agent.py`.

### 3.5 Where the LLM is called

`get_llm()` in `llm.py`: if the environment variable `LLM_API_KEY` is non-empty it returns `OpenAICompatibleLLM`, otherwise `OfflineLLM`. There is no warning, log line or error when the key is missing. The only visible sign is the backend name: `cli.py` prints `Churn retention agent ready (LLM: <name>)` and `print_log` prints `LLM BACKEND:`. The names are `openai-compatible:<model>` and `offline-rule-based-planner`.

`OpenAICompatibleLLM.decide`:
- Builds a chat message list: a system prompt (`SYSTEM_PROMPT` with `TOOL_DESCRIPTIONS`), the user request, then for each earlier tool result an assistant message (the tool call as JSON) and a user message `TOOL RESULT: <json>`, then a note with the iterations left. On the last iteration it tells the model to give a final answer that says what is unresolved.
- Sends one POST to `<LLM_BASE_URL>/chat/completions` with `temperature: 0` and `response_format: {"type": "json_object"}`, 60 second timeout, using `urllib.request`. No retries, no streaming, no markdown-fence stripping.
- Parses `choices[0].message.content` with `json.loads`.
- Defaults: `LLM_BASE_URL=https://api.openai.com/v1`, `LLM_MODEL=gpt-4o-mini`.
- Whether Groq or Ollama accept `response_format=json_object` for the named models: **UNVERIFIED**.

`OfflineLLM.decide` is keyword and regex rules (section 5.2). It is not a language model.

### 3.6 The three tools

All three catch their own exceptions and return `{"error": "..."}` instead of raising. Registry: `TOOLS` in `agent.py`.

**1. `predict_churn(features: dict) -> dict`** in `tools/ml_tool.py`
- Technology: scikit-learn `GradientBoostingClassifier`, tuned with `GridSearchCV` (8 combinations, 5-fold, scored on ROC AUC), saved with joblib to `artifacts/churn_model_plain.joblib`. The saved bundle holds model, scaler, feature order, median defaults and metrics.
- Required inputs: `tenure` (0 to 100 months), `Contract` (`Month-to-month`, `One year`, `Two year`), `MonthlyCharges` (above 0, up to 500).
- Optional inputs: `gender`, `Partner`, `Dependents`, `PhoneService`, `PaperlessBilling`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`, `PaymentMethod`, `SeniorCitizen`, `TotalCharges`. Text values are checked against allowed lists; a bad value returns an error.
- Anything not given is filled with the training-set median. `TotalCharges` defaults to `tenure * MonthlyCharges`.
- Returns on success: `churn_probability` (3 decimals), `prediction` ("likely to churn" at 0.5 or above, else "unlikely to churn"), `risk_level` (high at 0.6 or above, medium at 0.35 or above, else low), `assumed_default_features` (list), `model_metrics` (accuracy, roc_auc, cv_roc_auc, best_params).
- Note: `assumed_default_features` also lists `TotalCharges` even though it is computed from tenure and monthly charges, and it lists every optional field the caller did not pass.
- Logged metrics: test accuracy 0.7993, ROC AUC 0.8413, CV ROC AUC 0.8469, on a stratified 20 percent split of 7021 rows (after dropping 22 duplicates). Source: `logs/test_logs.txt`. The README's "about 0.80 accuracy, 0.84 ROC AUC" matches.
- The tool description given to the LLM in `llm.py` names only 6 optional inputs, not all of the above.

**2. `search_policies(query: str, n_results: int = 3) -> dict`** in `tools/vector_tool.py`
- Technology: ChromaDB `PersistentClient` at `artifacts/chroma_db`, collection `retention_policies`, cosine distance, Chroma's default embedding model (all-MiniLM-L6-v2, downloaded on first use).
- Index source: the three files in `data/documents/` (`offer_catalog.md`, `retention_policy.md`, `service_guidelines.md`), split by blank-line paragraphs into chunks of about 500 characters with 80 characters of overlap. The logged build produced 7 chunks.
- Returns: `{"passages": [{"source": file name, "chunk": int, "distance": float, "text": str}, ...]}`. `n_results` is clamped to 1 to 5. Errors: empty query, empty index.
- Build command: `python -m tools.vector_tool build`.

**3. `query_graph(query_type: str, params: dict | None) -> dict`** in `tools/graph_tool.py`
- Technology: Neo4j via the `neo4j` Python driver. The graph data lives in Python constants in the same file and is written to the database by `setup_graph()` (it deletes everything in the database first with `MATCH (n) DETACH DELETE n`, then rebuilds).
- Schema: `Segment -[ELIGIBLE_FOR]-> Offer`, `Offer -[APPLIES_TO]-> Plan`, `Offer -[REQUIRES]-> Requirement`. 4 segments, 3 plans, 6 offers.
- Segment rule (`assign_segment`): One year or Two year contract maps to its own segment; month-to-month with tenure under 12 months is "New Month-to-Month", otherwise "Established Month-to-Month".
- `query_type` values (fixed whitelist, no free-form Cypher):
  - `offers_for_customer`, params `contract`, `tenure`, optional `internet_service`. Returns `{"segment": str, "offers": [{"offer", "description", "requirements": [...]}]}`, filtered by minimum tenure and plan.
  - `offer_requirements`, param `offer` (exact name, for example `Free Tech Support 6 Months`). Returns `{"offer", "description", "requirements": [...]}`.
  - `list_segments`, no params. Returns `{"segments": [{"name", "description"}]}`.
- Needs `NEO4J_URI`, `NEO4J_USER`, `NEO4J_PASSWORD`. Without them it returns an error that names the missing variables.
- Warning: `setup_graph()` wipes the whole target database. Never point `NEO4J_*` at a database that holds anything else.

## 4. What the deliverable is

### 4.1 Course requirement (as stated by the team lead for this file; the original course brief is not in the repo, so treat it as **UNVERIFIED** against the brief itself)

1. Three independent tools, each runnable on its own.
2. A LangGraph agent loop that stops after at most 5 iterations.
3. A real LLM making the decisions.
4. Answers backed by evidence from the tool outputs.

### 4.2 What a demo must visibly show to count as done

- The agent started with a real LLM backend. The first line printed by `python cli.py` must read `LLM: openai-compatible:<model>`, not `offline-rule-based-planner`. If it says offline, the demo does not meet requirement 3.
- A question that makes the LLM choose tools itself, with the per-iteration log visible (reasoning, action, tool input, tool output). At least one run must use all three tools, and the order must come from the LLM's reasoning over earlier results.
- A run that stops early (fewer than 5 iterations) and a run that is cut off at the cap with an "Unresolved" note.
- A run where information is missing and the agent asks the analyst instead of calling a tool.
- A run where a tool fails (for example Neo4j unreachable) and the agent says what is unresolved instead of crashing.
- The final answer cites tool outputs: the model probability and risk level, the offers from the graph with requirements, and policy passages with their source file.
- Each tool also runs alone: `python -m tools.ml_tool`, `python -m tools.vector_tool "<question>"`, `python -m tools.graph_tool`.

## 5. Current reality of the repo

### 5.1 What works (evidence: `logs/test_logs.txt`, commit `c371dc6`)

- `python tests/run_tests.py` reported 17 of 17 checks passed. The log shows Neo4j was reachable (graph build step OK) and the run was on Windows (a `WinError 10061` appears in the deliberate "Neo4j down" test).
- The three tools run independently and handle bad input (missing features, invalid contract value, empty query, unknown graph query type).
- The LangGraph loop, iteration counting, early stop, the ask-user path, tool-error handling and the cap all behave as the 8 agent scenarios expect, **with the offline planner**.
- The saved model and Chroma index are committed in `artifacts/`. They were not re-checked by running them here.

I did not run the tests or the code. All statements about behaviour come from reading the code and the committed log.

### 5.2 What only works offline

- Every one of the 17 passing checks uses `OfflineLLM` (`tests/run_tests.py` imports `OfflineLLM` and passes `llm=llm` to every scenario; the log shows `LLM BACKEND: offline-rule-based-planner` in each).
- `OfflineLLM` is a fixed set of keyword lists and regexes. It extracts features from the text (months, dollar amounts, contract phrases, "fiber", "dsl", payment method, "senior", "no tech support"), picks tools by trigger words ("churn", "risk", "offer", "policy", "terms", and so on), calls the ML tool first when a customer is described, and calls the graph only if the request mentions offers or the risk is 0.35 or higher. It matches six offer names exactly for requirement questions.
- Its final answer comes from `compose_answer`, which concatenates tool outputs. It does not write natural language and cannot weigh conflicting evidence (see the Autopay example in section 2). The policy passages it prints are the first 300 characters of the top two chunks, which can start mid-sentence (visible in the log).
- It contains a regex for Arabic "شهر" (month), so Arabic input is partly handled offline. Arabic anywhere else is **UNVERIFIED**.
- "17/17" therefore proves the tools, the loop and the error handling. It says nothing about whether an LLM can drive the loop.

### 5.3 What has never been run

- **The real LLM path (`OpenAICompatibleLLM`) has never been run.** `README.md` says so: "This backend was written but not tested because no API key was available". There is no test, log or session file that exercises it. Anything about Groq, Ollama or OpenAI behaviour is **UNVERIFIED**.
- Nothing is known about how a real model handles: the exact JSON shape, a refusal to stop, repeated calls to the same tool, hallucinated tool names or arguments, the iteration-cap message, or `response_format=json_object` on the chosen provider.
- `logs/session_log.jsonl` (written by `cli.py`) does not exist in the repo. No interactive session has been committed.
- The `.venv` flow of `run_all.py` and the macOS/Linux path are untested as far as the repo shows (the log is from Windows).
- Local mode (Ollama plus Docker Neo4j) and online mode (Groq plus Aura) from the README were not shown running. The log shows some Neo4j instance, not which.

### 5.4 Known weak spots (verified by reading code)

- **Missing `LLM_API_KEY` fails silently.** The agent quietly falls back to the offline planner. A demo can look fine and be fully offline. Check the backend name every time.
- **A wrong key, bad URL or timeout** returns status `error` with a final answer built from whatever tools already ran, plus "Unresolved: the LLM step failed (...)". No retry. If this happens on the first iteration, the answer is just the unresolved line.
- **No grounding check.** For a real LLM, the `final` answer text is accepted as is. The prompt says to use only tool values, but no code verifies it. Only the offline `compose_answer` is guaranteed to use tool output only.
- **The real-LLM message history is incomplete.** It replays tool calls and results but not earlier `reasoning`, and an `ask_user` turn ends the run. The CLI handles the follow-up by concatenating the answer onto the original request.
- **Effective cap is 4 tool calls**, not 5 (section 3.2).
- **The graph is only as good as the hand-written constants.** The graph filters offers by segment, minimum tenure and plan only. It does not check payment method, so Autopay Discount is returned to electronic-check customers.
- **The ML model's inputs are mostly defaults.** In Example A, 14 of the model's inputs are assumed. Probability depends on them.

### 5.5 Where the README disagrees with the code or the repo

| README says | Reality |
|---|---|
| "Maximum 5 iterations... On the last iteration the `limit` node writes a final answer" | On the last iteration, a requested tool call is refused inside `llm_node`, which composes the answer itself. The `limit` node is reached only through the no-op route. Max real tool calls is 4. |
| State has six fields | State has eight (`max_iterations`, `decision` also exist) |
| "`python tests/run_tests.py` ... same output as `logs/test_logs.txt`" | Output has the same checks, but the log contains Windows paths and Neo4j error text, and Chroma/Neo4j results can differ per machine. Model probabilities will differ if the model is retrained. |
| "`python -m tools.graph_tool`" runs the tool alone | It requires Neo4j variables and an already built graph; otherwise it prints an error JSON. |
| Architecture diagram `docs/architecture.png` / `.dot` | Shows `artifacts/churn_model.joblib`; the real file is `artifacts/churn_model_plain.joblib`. The diagram also draws `tool -> limit` and "5 iterations used" for the limit node, which as noted does not happen in practice. |
| "Data: ... 7043 customers" | True for the raw CSV. After the 22 duplicates are dropped in `preprocessing.py`, 7021 rows are used. |
| Files list omits `docs/`, `.gitignore`, `requirements.txt` details | Minor. `requirements.txt` has seven unpinned packages: pandas, scikit-learn, joblib, matplotlib, chromadb, neo4j, langgraph. No `openai` package is needed; `llm.py` uses `urllib`. |
| `config.py` comment: "Neo4j Aura Free is REQUIRED" | Any reachable Neo4j works (README says so). Comment is outdated. |
| `llm.py` header says offline planner "still decides each step... (it is not a fixed sequence)" | True, but it is keyword rules. It is not an LLM. |

## 6. Team ownership map

| Person | Owns |
|---|---|
| **Ezzeldeen** | LLM client and agent loop: `llm.py`, `agent.py` |
| **Beshoy** | The ML tool: `tools/ml_tool.py` (and, by extension, the model it loads) |
| **Menna** | EDA, data documentation, and the policy and offer documents: `data/documents/*.md` |
| **Shadi** | RAG on ChromaDB: `tools/vector_tool.py` |
| **Mohamed** | Neo4j graph: `tools/graph_tool.py` |
| **Osama** | UI, README, final integration |

Files with no owner named in the brief: `config.py`, `cli.py`, `run_all.py`, `setup_all.py`, `tests/run_tests.py`, `preprocessing.py`, `train_model.py`, `docs/`, `.gitignore`, `requirements.txt`, `artifacts/`, `logs/`, `data/Telco-Customer-Churn.csv`. Treat them as shared and **ask before changing them**. Probable owners (assumption, not stated): `preprocessing.py`/`train_model.py` and `artifacts/churn_model_plain.joblib` with Beshoy or Menna; `cli.py`, `run_all.py`, `tests/`, `docs/` with Osama. Confirm before relying on this.

**The rule:** read any part of the repo you need. Do not modify files owned by someone else without asking the owner first. If your task requires a change in someone else's file, stop, say which file and why, and wait for the owner's yes. Never edit the graph data, policy documents or model artifacts as a side effect of another task. Do not commit secrets. Do not run `setup_graph()` against a Neo4j database that is not the team's own demo database.

Note on history: the commits so far are from `BeshoySaeed1` (initial structure, data, project code) and `osama` / `osamaa-m7` (README, PDF, test logs). The ownership map above describes who is responsible going forward, not who wrote the code so far.

## 7. How to run it

Requirements: Python with a venv; `pip install -r requirements.txt`. Neo4j (Aura Free or local `neo4j:5` Docker) is needed for the graph tool and the full test suite. No `.env` file is read. Set variables in the same terminal that runs the project.

### Environment variables

| Variable | Used by | Default |
|---|---|---|
| `NEO4J_URI` | `config.py` | empty, no default |
| `NEO4J_USER` | `config.py` | `neo4j` |
| `NEO4J_PASSWORD` | `config.py` | empty, no default |
| `LLM_API_KEY` | `llm.py` `get_llm()` | unset means offline planner |
| `LLM_BASE_URL` | `llm.py` | `https://api.openai.com/v1` |
| `LLM_MODEL` | `llm.py` | `gpt-4o-mini` |

**Online mode** (README values): `LLM_API_KEY=<Groq key>`, `LLM_BASE_URL=https://api.groq.com/openai/v1`, `LLM_MODEL=llama-3.3-70b-versatile`, `NEO4J_URI=neo4j+s://<instance>.databases.neo4j.io` (`neo4j+ssc://` if the certificate check fails), plus `NEO4J_USER` and `NEO4J_PASSWORD` from the Aura credentials file (Aura calls the user `NEO4J_USERNAME`; the code reads `NEO4J_USER`). Not shown running.

**Local mode** (README values): `docker run -d --name neo4j-churn -p 7474:7474 -p 7687:7687 -e NEO4J_AUTH=neo4j/<password> neo4j:5`, `ollama pull llama3.1`, `NEO4J_URI=bolt://localhost:7687`, `NEO4J_USER=neo4j`, `LLM_API_KEY=ollama` (any non-empty text), `LLM_BASE_URL=http://localhost:11434/v1`, `LLM_MODEL=llama3.1`. Wait about 30 seconds after `docker run`. Not shown running.

**Offline mode:** leave `LLM_API_KEY` unset. You still need the `NEO4J_*` variables for graph results. Without them, `query_graph` returns an error and the agent reports it as unresolved.

PowerShell sets a variable with `$env:NAME="value"`; macOS/Linux uses `export NAME=value`.

### Commands

```bash
python run_all.py                    # venv, pip install, preprocess+train, Chroma index, Neo4j graph (if NEO4J_* set), tests
python setup_all.py                  # rebuild artifacts only; fails if NEO4J_* is not set (it always builds the graph)
python cli.py                        # terminal chat; type exit or quit to leave
python tests/run_tests.py            # 17 checks, offline planner only
python -m tools.ml_tool              # ML tool alone
python -m tools.vector_tool "free tech support terms"   # Chroma search alone
python -m tools.vector_tool build    # rebuild the Chroma index
python -m tools.graph_tool setup     # rebuild the Neo4j graph (wipes the database)
python -m tools.graph_tool           # graph tool demo query
```

`run_all.py` creates `.venv` and runs everything with that interpreter. The first Chroma run downloads the embedding model (about 80 MB, per README).

### Where things are saved

- Trained model: `artifacts/churn_model_plain.joblib`
- Chroma index: `artifacts/chroma_db/`
- Test output: `logs/test_logs.txt` (committed). `tests/run_tests.py` only prints to stdout; the committed log was saved by hand or by redirect. Save it yourself if you want a new copy.
- Chat sessions: `logs/session_log.jsonl`, appended by `cli.py`, not committed
- Neo4j data: in the Neo4j instance, not in the repo
- Note: `.gitignore` excludes `__pycache__/`, `*.pyc`, `.venv/` and `.env`

## 8. Glossary

- **Churn**: a customer leaving the company. In the dataset it is the `Churn` column (Yes/No), encoded as 1/0 for training.
- **Tool call**: one request from the agent to one of the three tools, with JSON arguments, returning a JSON result. Here: `predict_churn`, `search_policies`, `query_graph`.
- **Agent loop**: the cycle in `agent.py`: the LLM picks one action, the tool runs, the result goes back to the LLM, repeat until it answers, asks the user, or hits the cap.
- **Iteration cap**: the limit on loop cycles, `MAX_ITERATIONS = 5` in `config.py`. Each LLM decision counts as one iteration, including the final answer.
- **RAG** (retrieval-augmented generation): fetch relevant text from documents and give it to the model so its answer rests on those documents. Here, `search_policies` is the retrieval half, using ChromaDB over `data/documents/`. Note the answer step is not an LLM in offline mode.
- **Graph query**: a lookup in a graph database of nodes and relationships. Here, a fixed query in `tools/graph_tool.py` over segments, offers, plans and requirements in Neo4j.
- **Grounding**: stating only what the tool outputs support, and showing which output supports it. In this repo it is enforced by construction only in the offline `compose_answer`; for a real LLM it is only requested in the system prompt.
- **Offline planner**: `OfflineLLM` in `llm.py`, a rule-based stand-in used when `LLM_API_KEY` is not set. It picks tool calls with keywords and regexes. It is not a language model and produced all logged results.
