import json
import unittest
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import Mock, patch

from scripts import eval_toolcall as evaluation


class OfferedToolsTest(unittest.TestCase):
    def play_case(self, backend, offered, calls):
        observations = []

        def reply(messages):
            if len(messages) > 1:
                observations.extend(json.loads(m["content"]) for m in messages if m["role"] == "tool")
                return "done", None
            wire = [{"id": f"call_{i}", "function": {"name": name, "arguments": json.dumps(args)}}
                    for i, (name, args) in enumerate(calls)]
            markup = "".join("<tool_call>" + json.dumps({"name": name, "arguments": args}) + "</tool_call>"
                             for name, args in calls)
            return markup, wire

        def generate(model, tokenizer, messages, tools, args):
            return reply(messages)[0]

        def api(client, messages, tools, args, stream):
            return reply(messages)

        weather = Mock(wraps=evaluation.MOCK_RESULTS["get_current_weather"])
        with patch.dict(evaluation.MOCK_RESULTS, {"get_current_weather": weather}), \
                patch.object(evaluation, "generate", generate), patch.object(evaluation, "chat_api", api), \
                redirect_stdout(StringIO()) as output:
            evaluation.run_case("test", evaluation.get_tools(offered), SimpleNamespace(backend=backend, stream=0))
        self.assertEqual(output.getvalue().count("❌ [Tool Error]"), sum("error" in item for item in observations))
        return observations, weather.call_count

    def test_offered_unoffered_and_unknown_calls_in_both_backends(self):
        calls = [("calculate_math", {"expression": "2+2"}), ("get_current_weather", {"location": "北京"}),
                 ("unknown_example", {})]
        for backend in ("local", "api"):
            with self.subTest(backend=backend):
                observations, weather_calls = self.play_case(backend, ["calculate_math"], calls)
                self.assertEqual(weather_calls, 0)
                self.assertEqual(observations[0], {"result": "4"})
                self.assertIn("未提供", observations[1]["error"])
                self.assertIn("未知工具", observations[2]["error"])

    def test_empty_offer_never_dispatches_a_registered_tool(self):
        for backend in ("local", "api"):
            with self.subTest(backend=backend):
                observations, weather_calls = self.play_case(backend, [], [("get_current_weather", {"location": "北京"})])
                self.assertEqual(weather_calls, 0)
                self.assertIn("未提供", observations[0]["error"])

    def test_standalone_dispatch_without_a_case_remains_available(self):
        self.assertEqual(evaluation.execute_tool("calculate_math", {"expression": "6*7"}), {"result": "42"})


if __name__ == "__main__":
    unittest.main()
