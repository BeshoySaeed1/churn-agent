"""Phase 2: LangGraph agent with an iteration-limited loop.

Graph:  START -> llm_node -> (conditional) -> tool_node -> llm_node ...  -> END
  llm_node  : increments the iteration counter, asks the LLM for ONE decision
  route()   : conditional edge - go to tool_node, or finish
  tool_node : runs the chosen tool, stores a JSON result, logs the iteration
"""
import json
import operator
import re
import time
from datetime import datetime, timezone
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph

from config import MAX_ITERATIONS
from llm import OfflineLLM, compose_answer, get_llm
from tools.graph_tool import OFFERS, QUERIES, query_graph
from tools.ml_tool import ALLOWED, predict_churn
from tools.vector_tool import search_policies


class AgentState(TypedDict):
    user_request: str
    max_iterations: int
    iteration: int
    decision: dict
    tool_results: Annotated[list, operator.add]   # [{"tool","input","output"}]
    log: Annotated[list, operator.add]            # one entry per iteration
    final_answer: str
    status: str                                    # running | final | ask_user | max_iterations | error


TOOLS = {
    "predict_churn": lambda a: predict_churn(a.get("features")),
    "search_policies": lambda a: search_policies(a.get("query"), a.get("n_results", 3)),
    "query_graph": lambda a: query_graph(a.get("query_type"), a.get("params")),
}


def _match_allowed(value, allowed):
    if not isinstance(value, str):
        return value
    cleaned = value.strip()
    for candidate in allowed:
        if cleaned.casefold() == candidate.casefold():
            return candidate
    return cleaned


def _number(value):
    if isinstance(value, str):
        cleaned = value.strip()
        try:
            return float(cleaned) if any(c in cleaned for c in ".eE") else int(cleaned)
        except ValueError:
            return value
    return value


def _normalize_args(tool, args):
    """Normalize model-produced values to the shapes expected by our tools."""
    args = dict(args or {})
    if tool == "predict_churn":
        features = dict(args.get("features") or {})
        for key, allowed in ALLOWED.items():
            if key in features:
                features[key] = _match_allowed(features[key], allowed)
        for key in ("tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"):
            if key in features:
                features[key] = _number(features[key])
        args["features"] = features
    elif tool == "query_graph":
        if "query_type" in args:
            args["query_type"] = _match_allowed(args["query_type"], list(QUERIES))
        params = dict(args.get("params") or {})
        if "contract" in params:
            params["contract"] = _match_allowed(params["contract"], ALLOWED["Contract"])
        if "internet_service" in params:
            params["internet_service"] = _match_allowed(params["internet_service"], ALLOWED["InternetService"])
        if "offer" in params:
            params["offer"] = _match_allowed(params["offer"], [offer[0] for offer in OFFERS])
        if "tenure" in params:
            params["tenure"] = _number(params["tenure"])
        args["params"] = params
    elif tool == "search_policies":
        if isinstance(args.get("query"), str):
            args["query"] = args["query"].strip()
        if "n_results" in args:
            args["n_results"] = _number(args["n_results"])
    return args


def _unsupported_numbers(answer, tool_results):
    def numbers(text):
        return {float(token.replace(",", "").rstrip("%")) for token in
                re.findall(r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?%?", text)}
    supported = numbers(json.dumps([r.get("output") for r in tool_results], ensure_ascii=False))
    return numbers(answer) - supported


def _trace_entry(iteration, backend, started, raw_response, fallback_error=None):
    entry = {"iteration": iteration,
             "timestamp": datetime.now(timezone.utc).isoformat(),
             "latency_ms": round((time.perf_counter() - started) * 1000, 2),
             "model": getattr(backend, "name", type(backend).__name__),
             "raw_response": raw_response}
    if fallback_error:
        entry["fallback_error"] = fallback_error
    return entry


def build_agent(llm=None):
    llm = llm or get_llm()

    def llm_node(state: AgentState):
        it = state["iteration"] + 1
        probe = {**state, "iteration": it}
        started = time.perf_counter()
        fallback_error = None
        active_llm = llm
        raw_response = None
        try:
            d = llm.decide(probe)
            if not isinstance(d, dict) or d.get("action") not in ("call_tool", "ask_user", "final"):
                raise ValueError(f"bad decision from LLM: {d!r}")
            required_field = {"ask_user": "question", "final": "answer"}.get(d["action"])
            if required_field and not isinstance(d.get(required_field), str):
                raise ValueError(f"LLM {d['action']} decision must include a string {required_field!r}")
        except Exception as e:  # LLM failure must not crash the agent
            fallback_error = f"{type(e).__name__}: {e}"
            active_llm = OfflineLLM()
            try:
                d = active_llm.decide(probe)
            except Exception as fallback_exception:
                entry = _trace_entry(it, llm, started, None, fallback_error)
                entry.update(action="llm_error", fallback_error=f"{type(fallback_exception).__name__}: {fallback_exception}")
                return {"iteration": it, "status": "error", "decision": {"action": "final"},
                        "final_answer": compose_answer(state) + f"\nUnresolved: the LLM and offline fallback failed ({fallback_error}; {type(fallback_exception).__name__}: {fallback_exception}).",
                        "log": [entry]}
        raw_response = getattr(llm, "last_raw_response", None)
        entry = _trace_entry(it, active_llm, started, raw_response, fallback_error)
        entry.update(reasoning=d.get("reasoning", ""), action=d["action"])
        upd: dict[str, Any] = {"iteration": it, "decision": d}
        if d["action"] == "call_tool":
            if d.get("tool") not in TOOLS:
                # unknown tool: record an error result instead of crashing; the next iteration can react
                entry.update(tool=d.get("tool"), tool_input=d.get("args"))
                err = {"error": f"unknown tool {d.get('tool')!r}. Valid: {list(TOOLS)}"}
                entry["tool_output"] = err
                upd["tool_results"] = [{"tool": str(d.get("tool")), "input": d.get("args"), "output": err}]
                upd["decision"] = {"action": "noop"}
            elif it >= state["max_iterations"]:
                # last iteration cannot be spent on a tool whose result nobody could read
                upd.update(status="max_iterations", decision={"action": "final"})
                entry["action"] = "stopped_at_limit"
                upd["final_answer"] = compose_answer({**state, "status": "max_iterations"})
        elif d["action"] == "ask_user":
            upd.update(status="ask_user", final_answer=d["question"])
            entry["question"] = d["question"]
        else:
            unsupported = _unsupported_numbers(d["answer"], state["tool_results"])
            if unsupported:
                upd.update(status="final", final_answer="Grounding check failed: unsupported numeric claims were removed.\n" + compose_answer(state))
                entry["grounding"] = {"passed": False, "unsupported_numeric_claim_count": len(unsupported)}
            else:
                upd.update(status="final", final_answer=d["answer"])
                entry["grounding"] = {"passed": True, "unsupported_numeric_claim_count": 0}
        upd["log"] = [entry]
        return upd

    def tool_node(state: AgentState):
        d = state["decision"]
        repeated_error_confirmed = False
        try:
            normalized = _normalize_args(d["tool"], d.get("args"))
            prior_errors = [r for r in state["tool_results"] if r.get("tool") == d["tool"]
                            and r.get("input") == normalized and "error" in r.get("output", {})]
            repeated_error_confirmed = (len(prior_errors) >= 2 and
                                         prior_errors[-1]["output"]["error"] == prior_errors[-2]["output"]["error"])
            if repeated_error_confirmed:
                previous_error = prior_errors[-1]["output"]["error"]
                out = {"error": f"blocked repeated failing tool call; previous error: {previous_error}"}
            else:
                out = TOOLS[d["tool"]](normalized)
        except Exception as e:
            normalized = d.get("args")
            prior_errors = []
            out = {"error": f"{type(e).__name__}: {e}"}
        entry = {**state["log"][-1], "tool": d["tool"], "tool_input": normalized, "tool_output": out}
        if repeated_error_confirmed:
            entry["repeat_blocked"] = True
        # replace the iteration's log entry with the completed one (same iteration number)
        result_log = {**entry, "tool_result_logged": True, "tool": d["tool"],
                      "tool_input": normalized, "tool_output": out}
        if repeated_error_confirmed:
            result_log["repeat_blocked"] = True
        return {"tool_results": [{"tool": d["tool"], "input": normalized, "output": out}],
                "log": [result_log]}

    def route(state: AgentState):
        if state["status"] in ("final", "ask_user", "max_iterations", "error"):
            return END
        if state["decision"].get("action") == "call_tool":
            return "tool_node"
        if state["iteration"] >= state["max_iterations"]:   # noop on the last iteration
            return "limit"
        return "llm_node"

    def limit_node(state: AgentState):
        return {"status": "max_iterations", "final_answer": compose_answer({**state, "status": "max_iterations"})}

    g = StateGraph(AgentState)
    g.add_node("llm_node", llm_node)
    g.add_node("tool_node", tool_node)
    g.add_node("limit", limit_node)
    g.add_edge(START, "llm_node")
    g.add_conditional_edges("llm_node", route, {"tool_node": "tool_node", "llm_node": "llm_node", "limit": "limit", END: END})
    g.add_conditional_edges("tool_node", lambda s: "limit" if s["iteration"] >= s["max_iterations"] else "llm_node",
                            {"llm_node": "llm_node", "limit": "limit"})
    g.add_edge("limit", END)
    return g.compile(), llm


def run_agent(request: str, max_iterations: int = MAX_ITERATIONS, llm=None, verbose=True) -> dict:
    app, llm = build_agent(llm)
    init: AgentState = {"user_request": request, "max_iterations": max_iterations, "iteration": 0,
                        "decision": {}, "tool_results": [], "log": [], "final_answer": "", "status": "running"}
    final = app.invoke(init, {"recursion_limit": 50})
    if verbose:
        print_log(final, llm)
    return final


def print_log(state, llm=None):
    print("=" * 70)
    print("REQUEST:", state["user_request"])
    if llm:
        print("LLM BACKEND:", llm.name)
    for e in state["log"]:
        if e.get("tool_result_logged"):
            print(f"  iteration {e['iteration']} tool_output: {json.dumps(e['tool_output'], ensure_ascii=False)[:600]}")
        else:
            extra = ""
            if e["action"] == "call_tool":
                pass
            print(f"[iteration {e['iteration']}] action={e['action']} reasoning={e.get('reasoning','')!r}{extra}")
            print(f"  trace timestamp={e.get('timestamp')} latency_ms={e.get('latency_ms')} model={e.get('model')} raw_response={e.get('raw_response')!r}")
            if e.get("fallback_error"):
                print(f"  fallback_error={e['fallback_error']}")
            if e.get("grounding") is not None:
                print(f"  grounding={json.dumps(e['grounding'], ensure_ascii=False)}")
        if e.get("tool_input") is not None and e.get("tool_result_logged"):
            print(f"  iteration {e['iteration']} tool={e['tool']} tool_input={json.dumps(e['tool_input'], ensure_ascii=False)}")
            if e.get("repeat_blocked"):
                print("  repeat_blocked=true")
    print(f"STATUS: {state['status']}  ITERATIONS USED: {state['iteration']}/{state['max_iterations']}")
    print("FINAL ANSWER:\n" + state["final_answer"])
