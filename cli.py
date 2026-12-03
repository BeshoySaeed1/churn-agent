"""Simple command-line chat: python cli.py   (type 'exit' to quit)"""
import json
from agent import build_agent, print_log
from config import LOG_DIR, MAX_ITERATIONS


def main():
    app, llm = build_agent()
    print(f"Churn retention agent ready (LLM: {llm.name}). Type 'exit' to quit.")
    LOG_DIR.mkdir(exist_ok=True)
    pending = ""
    while True:
        q = input("\nYou> ").strip()
        if q.lower() in ("exit", "quit"):
            break
        if not q:
            continue
        request = (pending + " " + q).strip()   # if the agent asked a question, the answer is added to the request
        state = {"user_request": request, "max_iterations": MAX_ITERATIONS, "iteration": 0, "decision": {},
                 "tool_results": [], "log": [], "final_answer": "", "status": "running"}
        final = app.invoke(state, {"recursion_limit": 50})
        print_log(final, llm)
        with open(LOG_DIR / "session_log.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"request": request, "log": final["log"], "answer": final["final_answer"]}, ensure_ascii=False) + "\n")
        pending = request if final["status"] == "ask_user" else ""


if __name__ == "__main__":
    main()
