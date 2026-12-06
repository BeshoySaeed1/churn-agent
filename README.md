# Customer Churn Retention Agent (LangGraph + ML + ChromaDB + Neo4j)

Course: Introduction to Data Science, Project 6 (Customer Churn Retention Agent).
An agent built with LangGraph that predicts customer churn and recommends retention offers, using three tools:

| Tool | Technology | File | What it does |
|---|---|---|---|
| `predict_churn` | scikit-learn (GradientBoosting), saved with joblib | `tools/ml_tool.py` | churn probability from customer features |
| `search_policies` | ChromaDB | `tools/vector_tool.py` | semantic search over retention policy / offer / guideline documents |
| `query_graph` | Neo4j | `tools/graph_tool.py` | segments, offers, eligibility requirements |

Data: IBM Telco Customer Churn CSV (`data/Telco-Customer-Churn.csv`, 7043 customers). The documents in `data/documents/` and the offers in the graph are **synthetic, written for this demo**. Model accuracy is not the goal of the course project (about 0.80 accuracy, 0.84 ROC AUC on a held-out 20%).

## Install (from scratch)

```bash
git clone https://github.com/BeshoySaeed1/churn-agent
cd churn-agent
python -m venv .venv
.venv\Scripts\activate          # Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Then set the environment variables for one of the two modes in the next section (in the same terminal window) and run:

```bash
python run_all.py   # venv check, install, train, Chroma index, Neo4j graph (if NEO4J_* is set), tests
```

`python setup_all.py` only rebuilds the artifacts (preprocessing + training, Chroma index, Neo4j graph). You do not need it after `run_all.py`.

The first Chroma run downloads a small embedding model (all-MiniLM-L6-v2, ~80 MB). Saved artifacts are already included in `artifacts/`.

## Environment settings: online mode and local mode

Any reachable Neo4j works: Neo4j Aura Free (online) or a local `neo4j:5` Docker container (local). The code reads only the variables below. No `.env` file is used; set them in the terminal.

| Variable | Online mode (Groq + Neo4j Aura) | Local mode (Ollama + Docker neo4j:5) |
|---|---|---|
| `NEO4J_URI` | `neo4j+s://<instance-id>.databases.neo4j.io` (use `neo4j+ssc://` if the certificate check fails) | `bolt://localhost:7687` |
| `NEO4J_USER` | the user from your Aura credentials file (it is called `NEO4J_USERNAME` there; the code reads `NEO4J_USER`) | `neo4j` |
| `NEO4J_PASSWORD` | the password from your Aura credentials file | the password you set in `NEO4J_AUTH` |
| `LLM_API_KEY` | your Groq API key | any non-empty text, for example `ollama` (Ollama ignores it, but the code needs it to switch the LLM on) |
| `LLM_BASE_URL` | `https://api.groq.com/openai/v1` | `http://localhost:11434/v1` |
| `LLM_MODEL` | `llama-3.3-70b-versatile` (change this to the model you use) | `llama3.1` (change this to the model you pulled) |

If `LLM_API_KEY` is not set, the offline rule-based planner is used. `NEO4J_URI` and `NEO4J_PASSWORD` have no defaults. `LLM_BASE_URL` defaults to `https://api.openai.com/v1` and `LLM_MODEL` to `gpt-4o-mini`.

**Online mode (PowerShell):**

```powershell
$env:NEO4J_URI="neo4j+s://<instance-id>.databases.neo4j.io"
$env:NEO4J_USER="<user from the credentials file>"
$env:NEO4J_PASSWORD="<your password>"
$env:LLM_API_KEY="<your Groq key>"
$env:LLM_BASE_URL="https://api.groq.com/openai/v1"
$env:LLM_MODEL="llama-3.3-70b-versatile"
```

**Local mode (PowerShell):**

```powershell
docker run -d --name neo4j-churn -p 7474:7474 -p 7687:7687 -e NEO4J_AUTH=neo4j/<your password> neo4j:5
ollama pull llama3.1
$env:NEO4J_URI="bolt://localhost:7687"
$env:NEO4J_USER="neo4j"
$env:NEO4J_PASSWORD="<your password>"
$env:LLM_API_KEY="ollama"
$env:LLM_BASE_URL="http://localhost:11434/v1"
$env:LLM_MODEL="llama3.1"
```

Wait about 30 seconds after `docker run` before `python run_all.py`. On Mac/Linux use `export NAME=value` instead of `$env:NAME="value"`. Set the variables in the same window that runs the project; a new window starts with none of them. Never write the password into the repository.

Without the `NEO4J_*` variables, `run_all.py` skips the graph step and the graph checks fail.

## Run

```bash
python cli.py                 # chat in the terminal
python tests/run_tests.py     # 17 checks, same output as logs/test_logs.txt
python -m tools.ml_tool       # each tool also runs alone
python -m tools.vector_tool "free tech support terms"
python -m tools.graph_tool
```

The CLI starts with `Churn retention agent ready (LLM: <backend>). Type 'exit' to quit.` For every question it prints each iteration (reasoning, action, tool input, tool output) and then the final answer. Type `exit` or `quit` to leave. Each session is appended to `logs/session_log.jsonl`.

Example: `Customer has tenure 2 months, month-to-month contract, pays $85 monthly, fiber internet. Is he likely to churn? What offer can we give and what are the terms?`

Example with missing details: `which customers are at risk of churning?` The agent asks for the details it needs (tenure, contract type, monthly charges). Answer with `tenure 5 months, month-to-month contract, monthly charges 90` and it continues; your answer is added to the request.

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

## Architecture

![Architecture diagram](docs/architecture.png)

Source: `docs/architecture.dot`.

## Files
```
run_all.py  config.py  preprocessing.py  train_model.py  setup_all.py  llm.py  agent.py  cli.py
tools/ml_tool.py  tools/vector_tool.py  tools/graph_tool.py
data/  artifacts/ (churn_model_plain.joblib, chroma_db/)  logs/test_logs.txt  docs/  tests/run_tests.py
```

## Notes for the discussion
Everyone on the team should be able to explain: how the data was cleaned, encoded, split and scaled (`preprocessing.py`), how the model was tuned and saved (`train_model.py`, plain scripts; run them together because `train_model.py` uses the variables from `preprocessing.py`), how chunks and embeddings work (`vector_tool.py`), the graph schema (`graph_tool.py`: Segment -[ELIGIBLE_FOR]-> Offer -[APPLIES_TO]-> Plan, Offer -[REQUIRES]-> Requirement), and the loop in `agent.py`.
