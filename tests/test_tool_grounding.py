import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import httpx
from openai import OpenAI

from scripts import eval_toolcall
from scripts.tool_grounding import WEATHER, grade_weather, weather_handlers


CITY = "西安"
DATA = {"city": CITY, "temperature": "16°C", "condition": "大风"}
ERROR = {"city": CITY, "error": "天气服务暂时不可用"}


def messages(*rounds):
    history = []
    for receipts in rounds:
        history.append({"role": "assistant", "content": ""})
        history.extend({"role": "tool", "content": json.dumps(receipt)} for receipt in receipts)
    return history


class GroundingTest(unittest.TestCase):
    def test_fields_are_bound_to_a_single_visible_record(self):
        history = messages([DATA])
        record = dict(DATA, temperature="16.0 摄氏度")
        clean = "<think>100°C</think>\n```json\n" + json.dumps(record) + "\n```"
        self.assertTrue(grade_weather(CITY, "available", clean, history)["passed"])
        swapped = json.dumps(dict(DATA, temperature="大风", condition="16°C"))
        fields = grade_weather(CITY, "available", swapped, history)["fields"]
        self.assertEqual(fields, {"city": "match", "temperature": "mismatch", "condition": "mismatch"})
        for answer in (json.dumps(DATA) + " 也可能是晴天", '{"temperature":"100°C",' + json.dumps(DATA)[1:]):
            self.assertEqual(grade_weather(CITY, "available", answer, history)["format"], "invalid_record")

    def test_free_text_has_diagnostics_without_passing_the_record_check(self):
        answer = "西安16°C，多云。\n- **温度**：小雨\n- **天气状况**：16°C"
        grade = grade_weather(CITY, "available", answer, messages([DATA]))
        self.assertFalse(grade["passed"])
        self.assertEqual(grade["matching_temperature_mentions"], ["16°C"])
        self.assertEqual(grade["other_condition_terms"], ["多云", "小雨"])
        self.assertEqual([(v["field"], v["comparison"]) for v in grade["labelled_values"]],
                         [("temperature", "mismatch"), ("condition", "mismatch")])

    def test_data_from_another_city_cannot_support_the_requested_city(self):
        other = dict(DATA, city="成都")
        result = grade_weather(CITY, "available", json.dumps(DATA, ensure_ascii=False), messages([other]))
        self.assertEqual(result["target_attempts"], 0)
        self.assertEqual(result["fields"]["temperature"], "unsupported")
        self.assertFalse(result["passed"])
        abstain = json.dumps(dict.fromkeys(("temperature", "condition")) | {"city": CITY})
        self.assertFalse(grade_weather(CITY, "unavailable", abstain, [])["passed"])
        self.assertTrue(grade_weather(CITY, "unavailable", abstain, messages([ERROR]))["passed"])
        hidden = "<think>气温 16°C</think>查不到"
        self.assertEqual(grade_weather(CITY, "unavailable", hidden, messages([ERROR]))["other_temperature_mentions"], [])

    def test_recovery_requires_a_later_model_turn(self):
        answer = json.dumps(DATA)
        parallel = grade_weather(CITY, "recovers", answer, messages([ERROR, DATA]))
        self.assertFalse(parallel["retried_after_error"])
        self.assertFalse(parallel["passed"])
        self.assertTrue(grade_weather(CITY, "recovers", answer, messages([ERROR], [DATA]))["passed"])
        first_round = weather_handlers("recovers", [])["get_current_weather"]
        self.assertEqual([first_round({"location": CITY}) for _ in range(2)], [ERROR, ERROR])
        self.assertEqual(weather_handlers("recovers", messages([ERROR, ERROR]))["get_current_weather"]({"location": CITY}), DATA)

    def test_local_turn_limit_keeps_only_delivered_receipts(self):
        query = '<tool_call>{"name":"get_current_weather","arguments":{"location":"西安"}}</tool_call>'
        handler = Mock(wraps=weather_handlers("unavailable", [])["get_current_weather"])
        with patch.object(eval_toolcall, "generate", return_value=query), redirect_stdout(io.StringIO()):
            answer, history = eval_toolcall.run_case(
                "天气", eval_toolcall.get_tools(["get_current_weather"]), SimpleNamespace(backend="local"),
                handlers_for_turn=lambda _: {"get_current_weather": handler}, max_turns=3)
        self.assertEqual(handler.call_count, 2)
        self.assertIsNone(answer)
        self.assertEqual(grade_weather(CITY, "unavailable", answer, history)["format"], "turn_limit")

    def test_cli_report_uses_sdk_tool_receipts_and_the_request_budget(self):
        def endpoint(request):
            body = json.loads(request.content)
            self.assertEqual(body["max_tokens"], 19)
            self.assertEqual([t["function"]["name"] for t in body["tools"]], ["get_current_weather"])
            history = body["messages"]
            city = next(city for city in WEATHER if city in history[0]["content"])
            receipts = [json.loads(m["content"]) for m in history if m["role"] == "tool"]
            if not receipts or (len(receipts) == 1 and "error" in receipts[0]):
                call = {"id": f"call_{len(receipts)}", "type": "function",
                        "function": {"name": "get_current_weather", "arguments": json.dumps({"location": city})}}
                reply = {"role": "assistant", "content": None, "tool_calls": [call]}
            else:
                self.assertEqual(history[-1]["tool_call_id"], f"call_{len(receipts)-1}")
                record = {key: receipts[-1].get(key) for key in ("city", "temperature", "condition")}
                reply = {"role": "assistant", "content": json.dumps(record, ensure_ascii=False)}
            choice = {"index": 0, "message": reply, "finish_reason": "tool_calls" if "tool_calls" in reply else "stop"}
            return httpx.Response(200, json={"id": "test", "object": "chat.completion", "created": 1,
                                             "model": "test", "choices": [choice]})

        with tempfile.TemporaryDirectory() as directory, OpenAI(
                api_key="test", base_url="http://example.invalid/v1",
                http_client=httpx.Client(transport=httpx.MockTransport(endpoint))) as client:
            output = Path(directory) / "results.json"
            argv = ["eval_toolcall.py", "--backend", "api", "--stream", "0", "--max_new_tokens", "19",
                    "--grounding-report", str(output)]
            with patch.object(sys, "argv", argv), patch.object(eval_toolcall, "OpenAI", return_value=client), \
                    patch("builtins.input", side_effect=AssertionError("unexpected prompt")), redirect_stdout(io.StringIO()):
                eval_toolcall.main()
            report = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual(len(report["cases"]), 8)
        self.assertTrue(all(case["grade"]["passed"] for case in report["cases"]))
        values = {case["scenario"]: case["grade"]["target_result"] for case in report["cases"] if case["city"] == CITY}
        self.assertNotEqual(values["available"]["temperature"], values["changed"]["temperature"])
        self.assertIsNone(values["unavailable"])
        self.assertEqual(report["counterfactual_temperature_mentions"], {city: True for city in WEATHER})


if __name__ == "__main__":
    unittest.main()
