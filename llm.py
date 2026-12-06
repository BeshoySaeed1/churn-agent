"""LLM backends. Both implement decide(state) -> one decision dict:

  {"action": "call_tool", "tool": name, "args": {...}, "reasoning": "..."}
  {"action": "ask_user", "question": "..."}
  {"action": "final", "answer": "..."}

1. OpenAICompatibleLLM : a real LLM (OpenAI, Ollama, Groq...) through the chat-completions API.
   Enable with LLM_API_KEY (and optionally LLM_BASE_URL, LLM_MODEL).
2. OfflineLLM          : a small rule-based planner, so the whole project runs with no API key.
   It still decides each step from the request and the previous tool results (it is not a fixed sequence).
"""
import json
import os
import re
import sys
import time
import urllib.request

TOOL_DESCRIPTIONS = """Tools:
1. predict_churn(features): ML model. args {"features": {"tenure": months, "Contract": "Month-to-month|One year|Two year", "MonthlyCharges": number, optional "InternetService": "DSL|Fiber optic|No", "PaymentMethod": ..., "SeniorCitizen": 0|1, "TechSupport": "Yes|No"}}. Needs tenure, Contract, MonthlyCharges.
2. search_policies(query): ChromaDB semantic search over retention policy, offer catalog and service guideline documents. args {"query": "text"}.
3. query_graph(query_type, params): Neo4j. query_type "offers_for_customer" params {"contract","tenure","internet_service"} ; "offer_requirements" params {"offer"} ; "list_segments" params {}."""

SYSTEM_PROMPT = """You are a customer retention assistant. Each turn answer with ONE JSON object only:
{"action":"call_tool","tool":"...","args":{...},"reasoning":"short"} OR {"action":"ask_user","question":"..."} OR {"action":"final","answer":"..."}.
Use tools to get facts. Stop as soon as you have enough. Never invent numbers, offers or policies: the final answer may only use values from tool results. If a tool returned an error, do not repeat the same call; say what is unresolved. If the user did not give required inputs, ask for them.
""" + TOOL_DESCRIPTIONS


class OpenAICompatibleLLM:
    def __init__(self):
        self.key = os.environ["LLM_API_KEY"]
        self.base = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        self.model = os.getenv("LLM_MODEL", "gpt-4o-mini")
        self.name = f"openai-compatible:{self.model}"
        self.last_raw_response = None
        self.last_latency_ms = None

    @staticmethod
    def _parse_decision(text):
        """Accept a JSON object directly or embedded in a fenced/prose response."""
        if not isinstance(text, str):
            raise ValueError("LLM response content was not text")
        candidate = text.strip()
        if candidate.startswith("```"):
            candidate = re.sub(r"^```(?:json)?\s*|\s*```$", "", candidate, flags=re.IGNORECASE).strip()
        start, end = candidate.find("{"), candidate.rfind("}")
        if start < 0 or end < start:
            raise ValueError("LLM response did not contain a JSON object")
        decision = json.loads(candidate[start:end + 1])
        if not isinstance(decision, dict):
            raise ValueError("LLM response JSON must be an object")
        return decision

    def decide(self, state):
        self.last_raw_response = None
        self.last_latency_ms = None
        msgs = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": state["user_request"]}]
        for r in state["tool_results"]:
            msgs.append({"role": "assistant", "content": json.dumps({"action": "call_tool", "tool": r["tool"], "args": r["input"]})})
            msgs.append({"role": "user", "content": "TOOL RESULT: " + json.dumps(r["output"])})
        left = state["max_iterations"] - state["iteration"]
        msgs.append({"role": "user", "content": f"Iterations left after this one: {left}. "
                     + ("This is the last iteration: you must give a final answer that says what you found and what is unresolved." if left == 0 else "")})
        started = time.perf_counter()
        for attempt in range(2):
            if attempt:
                msgs.append({"role": "user", "content": "Your previous response was not a valid JSON object. Return only the JSON object, with no prose or code fences."})
            body = json.dumps({"model": self.model, "messages": msgs, "temperature": 0,
                               "response_format": {"type": "json_object"}}).encode()
            req = urllib.request.Request(self.base + "/chat/completions", body,
                                         {"Authorization": f"Bearer {self.key}", "Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=60) as response:
                text = json.load(response)["choices"][0]["message"]["content"]
            self.last_raw_response = text
            self.last_latency_ms = round((time.perf_counter() - started) * 1000, 2)
            try:
                return self._parse_decision(text)
            except (ValueError, json.JSONDecodeError):
                if attempt:
                    raise
        raise ValueError("LLM response could not be parsed")


# ---------------- offline planner ----------------
def extract_features(text: str) -> dict:
    t = text.lower()
    f = {}
    m = re.search(r"(\d+(?:\.\d+)?)\s*(?:months?|شهر)", t) or re.search(r"tenure\D{0,10}(\d+(?:\.\d+)?)", t)
    if m:
        f["tenure"] = float(m.group(1))
    m = re.search(r"(?:\$|monthly(?: charges?| bill)?\D{0,12}|pays?\D{0,6}\$?)(\d+(?:\.\d+)?)", t)
    if m and (m.group(1) != str(f.get("tenure"))):
        f["MonthlyCharges"] = float(m.group(1))
    if "month-to-month" in t or "month to month" in t:
        f["Contract"] = "Month-to-month"
    elif "two year" in t or "two-year" in t or "2 year" in t:
        f["Contract"] = "Two year"
    elif "one year" in t or "one-year" in t or "1 year" in t:
        f["Contract"] = "One year"
    if "fiber" in t:
        f["InternetService"] = "Fiber optic"
    elif "dsl" in t:
        f["InternetService"] = "DSL"
    if "electronic check" in t:
        f["PaymentMethod"] = "Electronic check"
    elif "credit card" in t:
        f["PaymentMethod"] = "Credit card (automatic)"
    elif "bank transfer" in t:
        f["PaymentMethod"] = "Bank transfer (automatic)"
    if "senior" in t:
        f["SeniorCitizen"] = 1
    if "no tech support" in t:
        f["TechSupport"] = "No"
    return f


class OfflineLLM:
    name = "offline-rule-based-planner"

    def decide(self, state):
        req = state["user_request"]
        t = req.lower()
        done = {r["tool"]: r for r in state["tool_results"]}
        feats = extract_features(req)
        wants_ml = any(w in t for w in ["churn", "risk", "likely", "predict", "leave"])
        wants_policy = any(w in t for w in ["policy", "policies", "terms", "rule", "message", "communicat", "write", "draft", "email", "guideline", "how"])
        wants_offers = any(w in t for w in ["offer", "retain", "retention", "discount", "eligible", "keep", "save"])
        wants_req = "requirement" in t or "eligib" in t
        if not (wants_ml or wants_policy or wants_offers or wants_req):
            return {"action": "ask_user", "question": "I can predict churn risk, find retention offers and policies. What would you like to know? For a prediction give tenure (months), contract type and monthly charges."}

        # 1. ML first when the request is about a customer
        named_offer = re.search(r"(contract upgrade discount|loyalty credit|free tech support|fiber speed upgrade|autopay discount|welcome back bundle)", t)
        needs_customer = (wants_ml or wants_offers) and not (named_offer and not feats)
        if needs_customer and "predict_churn" not in done:
            missing = [k for k in ("tenure", "Contract", "MonthlyCharges") if k not in feats]
            if missing and "query_graph" not in done:
                names = {"tenure": "tenure in months", "Contract": "contract type (Month-to-month / One year / Two year)", "MonthlyCharges": "monthly charges"}
                return {"action": "ask_user", "question": "I need more details to run the churn model: " + ", ".join(names[m] for m in missing) + "."}
            if not missing:
                return {"action": "call_tool", "tool": "predict_churn", "args": {"features": feats},
                        "reasoning": "request is about a specific customer, so I need the churn probability first"}
        ml = done.get("predict_churn")
        ml_ok = ml and "error" not in ml["output"]
        risky = ml_ok and ml["output"]["churn_probability"] >= 0.35
        # 2. graph for offers (only if asked, or risk is not low)
        if "query_graph" not in done and "Contract" in feats and "tenure" in feats and (wants_offers or wants_req or risky):
            args = {"query_type": "offers_for_customer",
                    "params": {"contract": feats["Contract"], "tenure": feats["tenure"], **({"internet_service": feats["InternetService"]} if "InternetService" in feats else {})}}
            return {"action": "call_tool", "tool": "query_graph", "args": args,
                    "reasoning": "need eligible retention offers for this customer segment"}
        if "query_graph" not in done and wants_req and not feats:
            m = re.search(r"(contract upgrade discount|loyalty credit|free tech support|fiber speed upgrade|autopay discount|welcome back bundle)", t)
            if m:
                name = {"free tech support": "Free Tech Support 6 Months"}.get(m.group(1), m.group(1).title())
                return {"action": "call_tool", "tool": "query_graph", "args": {"query_type": "offer_requirements", "params": {"offer": name}},
                        "reasoning": "user asks about requirements of a named offer"}
        # 3. documents for terms / message wording
        if "search_policies" not in done and (wants_policy or wants_offers or (risky and "query_graph" in done)):
            q = req
            g = done.get("query_graph")
            if g and "error" not in g["output"] and g["output"].get("offers"):
                q = "terms of offer: " + g["output"]["offers"][0]["offer"] + ". " + req
            return {"action": "call_tool", "tool": "search_policies", "args": {"query": q, "n_results": 3},
                    "reasoning": "need policy and offer terms to answer accurately"}
        return {"action": "final", "answer": compose_answer(state)}


def compose_answer(state) -> str:
    """Final answer built ONLY from tool results (used by the offline planner and as a fallback)."""
    done = {r["tool"]: r["output"] for r in state["tool_results"]}
    lines, unresolved = [], []
    ml = done.get("predict_churn")
    if ml:
        if "error" in ml:
            unresolved.append(f"churn prediction failed: {ml['error']}")
        else:
            lines.append(f"Churn model: probability {ml['churn_probability']} ({ml['risk_level']} risk, {ml['prediction']}).")
            if ml["assumed_default_features"]:
                lines.append("Not provided, so the model assumed typical values for: " + ", ".join(ml["assumed_default_features"]) + ".")
    g = done.get("query_graph")
    if g:
        if "error" in g:
            unresolved.append(f"graph query failed: {g['error']}")
        elif "offers" in g:
            lines.append(f"Customer segment: {g['segment']}.")
            if g["offers"]:
                lines.append("Eligible offers from the graph:")
                for o in g["offers"]:
                    lines.append(f"- {o['offer']}: {o['description']} (requires: {'; '.join(o['requirements'])})")
            else:
                unresolved.append("the graph returned no eligible offers for this customer")
        elif "requirements" in g:
            lines.append(f"{g['offer']}: {g['description']}. Requirements: {'; '.join(g['requirements'])}.")
        elif "segments" in g:
            lines += [f"Segment {s['name']}: {s['description']}" for s in g["segments"]]
    v = done.get("search_policies")
    if v:
        if "error" in v:
            unresolved.append(f"document search failed: {v['error']}")
        else:
            lines.append("Relevant policy passages (source file in brackets):")
            for p in v["passages"][:2]:
                lines.append(f"- [{p['source']}] " + " ".join(p["text"].split())[:300])
    if state.get("status") == "max_iterations":
        unresolved.append("the 5 iteration limit was reached before I finished everything the request needed")
    if not lines and not unresolved:
        unresolved.append("no tool produced a result")
    if unresolved:
        lines.append("Unresolved: " + "; ".join(unresolved) + ".")
    return "\n".join(lines)


def get_llm():
    if os.getenv("LLM_API_KEY"):
        return OpenAICompatibleLLM()
    if os.getenv("ALLOW_OFFLINE", "").strip().lower() != "true":
        print("WARNING: LLM_API_KEY is missing; using the offline rule-based planner. "
              "Set ALLOW_OFFLINE=true to allow offline mode explicitly.", file=sys.stderr)
    return OfflineLLM()
