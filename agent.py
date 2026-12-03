"""Phase 2: LangGraph agent with an iteration-limited loop.

Graph:  START -> llm_node -> (conditional) -> tool_node -> llm_node ...  -> END
  llm_node  : increments the iteration counter, asks the LLM for ONE decision
  route()   : conditional edge - go to tool_node, or finish
  tool_node : runs the chosen tool, stores a JSON result, logs the iteration
"""
import json
import operator
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph

from config import MAX_ITERATIONS
from llm import compose_answer, get_llm
from tools.graph_tool import query_graph
from tools.ml_tool import predict_churn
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


def build_agent(llm=None):
    llm = llm or get_llm()

    def llm_node(state: AgentState):
        it = state["iteration"] + 1
        probe = {**state, "iteration": it}
        try:
            d = llm.decide(probe)
            if not isinstance(d, dict) or d.get("action") not in ("call_tool", "ask_user", "final"):
                raise ValueError(f"bad decision from LLM: {d!r}")
        except Exception as e:  # LLM failure must not crash the agent
            return {"iteration": it, "status": "error", "decision": {"action": "final"},
                    "final_answer": compose_answer(state) + f"\nUnresolved: the LLM step failed ({type(e).__name__}: {e}).",
                    "log": [{"iteration": it, "action": "llm_error", "error": str(e)}]}
        entry = {"iteration": it, "reasoning": d.get("reasoning", ""), "action": d["action"]}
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
            upd.update(status="final", final_answer=d["answer"])
        upd["log"] = [entry]
        return upd

    def tool_node(state: AgentState):
        d = state["decision"]
        try:
            out = TOOLS[d["tool"]](d.get("args") or {})
        except Exception as e:
            out = {"error": f"{type(e).__name__}: {e}"}
        entry = {**state["log"][-1], "tool": d["tool"], "tool_input": d.get("args"), "tool_output": out}
        # replace the iteration's log entry with the completed one (same iteration number)
        return {"tool_results": [{"tool": d["tool"], "input": d.get("args"), "output": out}],
                "log": [{"iteration": entry["iteration"], "tool_result_logged": True,
                         "tool": d["tool"], "tool_input": d.get("args"), "tool_output": out}]}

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
        if e.get("tool_input") is not None and e.get("tool_result_logged"):
            print(f"  iteration {e['iteration']} tool={e['tool']} tool_input={json.dumps(e['tool_input'], ensure_ascii=False)}")
    print(f"STATUS: {state['status']}  ITERATIONS USED: {state['iteration']}/{state['max_iterations']}")
    print("FINAL ANSWER:\n" + state["final_answer"])
