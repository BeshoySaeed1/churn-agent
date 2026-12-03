# Customer Churn Retention Agent (LangGraph + ML + ChromaDB + Neo4j)

Course: Introduction to Data Science, Project 6 (Customer Churn Retention Agent).
An agent built with LangGraph that predicts customer churn and recommends retention offers, using three tools:

| Tool | Technology | File | What it does |
|---|---|---|---|
| `predict_churn` | scikit-learn (GradientBoosting), saved with joblib | `tools/ml_tool.py` | churn probability from customer features |
| `search_policies` | ChromaDB | `tools/vector_tool.py` | semantic search over retention policy / offer / guideline documents |
| `query_graph` | Neo4j | `tools/graph_tool.py` | segments, offers, eligibility requirements |

Data: IBM Telco Customer Churn CSV (`data/Telco-Customer-Churn.csv`, 7043 customers). The documents in `data/documents/` and the offers in the graph are **synthetic, written for this demo**. Model accuracy is not the goal of the course project (about 0.80 accuracy, 0.84 ROC AUC on a held-out 20%).

## Install

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# Neo4j Aura Free is required (no Docker, no local Neo4j). Create a free instance at console.neo4j.io, then set:
#   Windows cmd:  set NEO4J_URI=neo4j+s://xxxxxxxx.databases.neo4j.io   set NEO4J_USER=neo4j   set NEO4J_PASSWORD=<your password>
#   PowerShell:   $env:NEO4J_URI="..."  $env:NEO4J_USER="neo4j"  $env:NEO4J_PASSWORD="..."
#   Mac/Linux:    export NEO4J_URI=... NEO4J_USER=neo4j NEO4J_PASSWORD=...
# Optional real LLM (otherwise the offline rule-based planner is used): set LLM_API_KEY, LLM_BASE_URL, LLM_MODEL
python run_all.py   # does everything below by itself (venv, install, train, Chroma, graph if NEO4J_* set, tests)
python setup_all.py           # runs preprocessing.py + train_model.py (saves the model), builds the Chroma index, builds the Neo4j graph
```
The first Chroma run downloads a small embedding model (all-MiniLM-L6-v2, ~80 MB). Saved artifacts are already included in `artifacts/`.

## Run

```bash
python cli.py                 # chat in the terminal
python tests/run_tests.py     # 17 checks, same output as logs/test_logs.txt
python -m tools.ml_tool       # each tool also runs alone
python -m tools.vector_tool "free tech support terms"
python -m tools.graph_tool
```
Example: `Customer has tenure 2 months, month-to-month contract, pays $85 monthly, fiber internet. Is he likely to churn? What offer can we give and what are the terms?`
If the agent asks for missing details, just answer; your answer is added to the request.

## The LLM (important, read this)
`llm.py` has two backends behind the same `decide(state)` function:
* **OpenAI-compatible LLM** (OpenAI, Groq, Ollama...): set `LLM_API_KEY` (and optionally `LLM_BASE_URL`, `LLM_MODEL`). **This backend was written but not tested** because no API key was available when the project was built.
* **Offline planner** (default, no key): a small rule-based "LLM" that reads the request and the previous tool results and picks the next action. It is what produced `logs/test_logs.txt`. It is not a real language model, so for the project discussion run it with a real LLM and be ready to say so.

## How the agent loop works (`agent.py`)
* State: `user_request`, `iteration`, `tool_results`, `log`, `status`, `final_answer`.
* `llm_node` adds 1 to `iteration` and asks the LLM for one action: call a tool, ask the user for missing information, or give the final answer.
* The conditional edge sends `call_tool` to `tool_node`; the tool result (JSON) goes back to the LLM. `final` and `ask_user` end the run. The run can stop after 1 iteration; it is not 5 fixed calls.
* Maximum 5 iterations (`config.MAX_ITERATIONS`). On the last iteration the `limit` node writes a final answer from the results so far and lists what is unresolved.
* Tools never raise: errors come back as `{"error": ...}`; unknown tool names, bad LLM output and LLM failures are caught too.
* Every iteration is logged: iteration number, reasoning, action, tool input, tool output (printed and saved to `logs/session_log.jsonl` by the CLI).
* The offline answer is built only from tool outputs. Features the user did not give are filled with typical values from the data, and the answer says which ones.

## Architecture diagram
`docs/architecture.png` (source: `docs/architecture.dot`).

## Files
```
run_all.py  config.py  preprocessing.py  train_model.py  setup_all.py  llm.py  agent.py  cli.py
tools/ml_tool.py  tools/vector_tool.py  tools/graph_tool.py
data/  artifacts/ (churn_model_plain.joblib, chroma_db/)  logs/test_logs.txt  docs/  tests/run_tests.py
```

## Notes for the discussion
Everyone on the team should be able to explain: how the data was cleaned, encoded, split and scaled (`preprocessing.py`), how the model was tuned and saved (`train_model.py`, plain scripts; run them together because `train_model.py` uses the variables from `preprocessing.py`), how chunks and embeddings work (`vector_tool.py`), the graph schema (`graph_tool.py`: Segment -[ELIGIBLE_FOR]-> Offer -[APPLIES_TO]-> Plan, Offer -[REQUIRES]-> Requirement), and the loop in `agent.py`.
