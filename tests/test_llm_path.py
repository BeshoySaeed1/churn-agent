"""Focused checks for the real LLM client and its agent safeguards."""
import io
import json
import os
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

from agent import _normalize_args, run_agent
from llm import OpenAICompatibleLLM


def _http_response(content):
    payload = json.dumps({"choices": [{"message": {"content": content}}]}).encode()
    return io.BytesIO(payload)


def _state():
    return {"user_request": "What is the cancellation policy?", "max_iterations": 5,
            "iteration": 1, "tool_results": []}


class FakeLLM:
    name = "test-fake"
    last_raw_response = None

    def __init__(self, decisions):
        self.decisions = iter(decisions)

    def decide(self, _state):
        decision = next(self.decisions)
        if isinstance(decision, Exception):
            raise decision
        return decision


class LLMClientTests(unittest.TestCase):
    def setUp(self):
        self.env = patch.dict(os.environ, {"LLM_API_KEY": "test-key", "LLM_MODEL": "test-model"})
        self.env.start()
        self.addCleanup(self.env.stop)

    @patch("llm.urllib.request.urlopen")
    def test_valid_json_and_fenced_json_parse(self, urlopen):
        urlopen.side_effect = [_http_response('{"action":"ask_user","question":"Need details"}'),
                               _http_response('```json\n{"action":"final","answer":"Done"}\n```')]
        client = OpenAICompatibleLLM()
        self.assertEqual(client.decide(_state())["action"], "ask_user")
        self.assertEqual(client.decide(_state())["action"], "final")
        self.assertEqual(urlopen.call_count, 2)

    @patch("llm.urllib.request.urlopen")
    def test_malformed_json_retries_once_with_correction(self, urlopen):
        urlopen.side_effect = [_http_response("not json"), _http_response('{"action":"ask_user","question":"Need details"}')]
        client = OpenAICompatibleLLM()
        self.assertEqual(client.decide(_state())["action"], "ask_user")
        self.assertEqual(urlopen.call_count, 2)
        retry_body = json.loads(urlopen.call_args_list[1].args[0].data)
        self.assertIn("Return only the JSON object", retry_body["messages"][-1]["content"])

    @patch("llm.urllib.request.urlopen")
    def test_second_malformed_response_fails(self, urlopen):
        urlopen.side_effect = [_http_response("bad"), _http_response("still bad")]
        with self.assertRaises(ValueError):
            OpenAICompatibleLLM().decide(_state())
        self.assertEqual(urlopen.call_count, 2)

    @patch("llm.urllib.request.urlopen")
    def test_http_429_is_propagated_for_agent_fallback(self, urlopen):
        urlopen.side_effect = HTTPError("https://example.test", 429, "rate limited", {}, None)
        with self.assertRaises(HTTPError) as caught:
            OpenAICompatibleLLM().decide(_state())
        self.assertEqual(caught.exception.code, 429)

    @unittest.skipUnless(os.getenv("LLM_API_KEY"), "requires a configured live LLM API key")
    def test_live_smoke(self):
        decision = OpenAICompatibleLLM().decide(_state())
        self.assertIn(decision.get("action"), {"call_tool", "ask_user", "final"})


class AgentSafeguardTests(unittest.TestCase):
    def test_tool_arguments_are_normalized(self):
        args = _normalize_args("predict_churn", {"features": {
            "tenure": " 2 ", "Contract": " month-to-month ", "MonthlyCharges": "85.5",
            "InternetService": "fiber optic"}})
        self.assertEqual(args["features"], {"tenure": 2, "Contract": "Month-to-month",
                                             "MonthlyCharges": 85.5, "InternetService": "Fiber optic"})
        graph_args = _normalize_args("query_graph", {"query_type": " OFFER_REQUIREMENTS ",
            "params": {"offer": "loyalty credit", "tenure": "12"}})
        self.assertEqual(graph_args, {"query_type": "offer_requirements",
                                      "params": {"offer": "Loyalty Credit", "tenure": 12}})

    def test_http_failure_falls_back_to_offline_planner(self):
        llm = FakeLLM([RuntimeError("provider unavailable")])
        result = run_agent("hello", llm=llm, verbose=False)
        self.assertEqual(result["status"], "ask_user")
        self.assertIn("fallback_error", result["log"][0])
        self.assertIn("offline-rule-based-planner", result["log"][0]["model"])

    def test_unknown_tool_and_iteration_cap(self):
        decision = {"action": "call_tool", "tool": "not_a_tool", "args": {}}
        result = run_agent("test", llm=FakeLLM([decision, decision]), max_iterations=2, verbose=False)
        self.assertEqual(result["status"], "max_iterations")
        self.assertEqual(result["iteration"], 2)
        self.assertEqual(result["tool_results"][0]["output"]["error"].split()[0], "unknown")

    @patch("agent.query_graph", return_value={"error": "database unavailable"})
    def test_repeated_tool_error_is_blocked_after_two_failures(self, query_graph):
        call = {"action": "call_tool", "tool": "query_graph", "args": {
            "query_type": "list_segments", "params": {}}}
        result = run_agent("test", llm=FakeLLM([call, call, call,
                          {"action": "final", "answer": "The graph is unavailable."}]), verbose=False)
        self.assertEqual(query_graph.call_count, 2)
        self.assertTrue(any(entry.get("repeat_blocked") for entry in result["log"]))

    def test_numeric_grounding_rejects_unverified_answer(self):
        result = run_agent("test", llm=FakeLLM([{"action": "final", "answer": "The customer has 42 months."}]), verbose=False)
        self.assertIn("Grounding check failed", result["final_answer"])
        self.assertFalse(result["log"][0]["grounding"]["passed"])


if __name__ == "__main__":
    unittest.main()
