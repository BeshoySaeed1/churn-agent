"""Run: python tests/run_tests.py  (needs Neo4j Aura env vars: NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD). Output is saved in logs/test_logs.txt"""
import contextlib, io, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from agent import print_log, run_agent
from llm import OfflineLLM
from tools import graph_tool
from tools.ml_tool import predict_churn
from tools.vector_tool import search_policies

results = []
def check(name, cond):
    results.append((name, bool(cond)))
    print(f"CHECK {'PASS' if cond else 'FAIL'}: {name}")

print("##### PART 1: TOOLS RUN INDEPENDENTLY #####")
r = predict_churn({"tenure": 2, "Contract": "Month-to-month", "MonthlyCharges": 85, "InternetService": "Fiber optic", "PaymentMethod": "Electronic check"})
print("ml:", json.dumps(r)); check("ML tool returns a probability", "churn_probability" in r)
r = predict_churn({"tenure": 5})
print("ml (missing):", r); check("ML tool reports missing features without crashing", "error" in r)
r = predict_churn({"tenure": 5, "Contract": "Weekly", "MonthlyCharges": 50})
print("ml (invalid):", r); check("ML tool rejects invalid contract", "error" in r)
r = search_policies("How long is the free tech support trial?")
print("chroma:", json.dumps(r)[:500]); check("Chroma tool returns passages", "passages" in r and r["passages"][0]["source"])
check("Chroma finds tech-support text", any("tech support" in p["text"].lower() for p in r["passages"]))
r = search_policies("   ")
check("Chroma tool rejects empty query", "error" in r)
r = graph_tool.query_graph("offers_for_customer", {"contract": "Two year", "tenure": 40})
print("neo4j:", json.dumps(r)[:500]); check("Graph tool returns offers", r.get("segment") == "Two Year Contract" and r["offers"])
r = graph_tool.query_graph("drop_database", {})
check("Graph tool rejects unknown query type", "error" in r)

print("\n##### PART 2: AGENT LOOP #####")
llm = OfflineLLM()
def scenario(title, req, **kw):
    print(f"\n----- {title} -----")
    s = run_agent(req, llm=llm, **kw)
    return s

s = scenario("1. Full request: predict, find offers, find terms",
    "Customer has tenure 2 months, month-to-month contract, pays $85 monthly, fiber internet, electronic check. Is he likely to churn? What retention offer can we give and what are the terms?")
tools_used = [r["tool"] for r in s["tool_results"]]
check("1 used all three tools, in a result-dependent order", set(tools_used) == {"predict_churn", "query_graph", "search_policies"} and tools_used[0] == "predict_churn")
check("1 stopped early (under 5 iterations)", s["iteration"] < 5 and s["status"] == "final")

s = scenario("2. Missing information -> ask the user", "Will my customer churn?")
check("2 asks the user and calls no tool", s["status"] == "ask_user" and not s["tool_results"])

s = scenario("3. Policy-only question -> one tool, early stop", "What is the policy when a customer asks to cancel?")
check("3 used only the vector tool and stopped", [r["tool"] for r in s["tool_results"]] == ["search_policies"] and s["iteration"] == 2)

s = scenario("4. Invalid input -> tool error handled",
    "Customer tenure 10 months, 90 monthly, weekly contract. Will he churn?")
check("4 no crash, question or error reported", s["status"] in ("ask_user", "final"))

s = scenario("5. Low-risk long-term customer",
    "Customer on a two year contract, tenure 60 months, monthly charges $40. Churn risk?")
check("5 produced answer from the ML result", s["status"] == "final" and "probability" in s["final_answer"])

print("\n----- 6. Graph database down -> tool error, agent continues -----")
good = graph_tool.NEO4J_URI
graph_tool.NEO4J_URI = "bolt://localhost:9999"
s = run_agent("Customer tenure 3 months, month-to-month, $85 monthly. Churn risk and which offers can we give?", llm=llm)
graph_tool.NEO4J_URI = good
check("6 agent survived the tool error and reported it as unresolved", "Unresolved" in s["final_answer"] and "probability" in s["final_answer"])

s = scenario("7. Iteration limit reached (max 2 here to force it)",
    "Customer tenure 2 months, month-to-month contract, pays $85 monthly, fiber internet. Likely to churn? Which offers and what are the terms?", max_iterations=2)
check("7 stopped at the limit and states what is unresolved", s["status"] == "max_iterations" and "Unresolved" in s["final_answer"] and s["iteration"] == 2)

s = scenario("8. Offer requirements question", "What are the eligibility requirements of the Loyalty Credit offer?")
check("8 graph tool used for requirements", "query_graph" in [r["tool"] for r in s["tool_results"]] and "Loyalty Credit" in s["final_answer"])

print("\n##### SUMMARY #####")
for n, ok in results: print(("PASS " if ok else "FAIL ") + n)
print(f"{sum(ok for _, ok in results)}/{len(results)} checks passed")
