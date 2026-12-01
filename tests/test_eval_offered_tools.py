import json
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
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

    def test_local_and_api_text_fallback_only_return_visible_named_calls(self):
        hidden = '<tool_call>{"name":"get_current_weather","arguments":{"location":"西安"}}</tool_call>'
        bad_shapes = '<tool_call>[]</tool_call><tool_call>null</tool_call><tool_call>{"arguments":{}}</tool_call>'
        args = json.dumps({"expression": "6*7"})
        visible = "<tool_call>" + json.dumps({"name": "calculate_math", "arguments": args}) + "</tool_call>"
        for thought in ("<think>" + hidden + "</think>", hidden + "</think>"):
            text = thought + bad_shapes + visible
            calls = evaluation.parse_tool_calls(text)
            self.assertEqual([call["name"] for call in calls], ["calculate_math"])
            self.assertEqual(evaluation.execute_tool(calls[0]), {"result": "42"})
            wire = evaluation.parse_tool_call_from_text(text)
            self.assertEqual(json.loads(wire[0]["function"]["arguments"]), {"expression": "6*7"})
            self.assertEqual(len(wire), 1)
        self.assertEqual(evaluation.parse_tool_calls("<think>" + hidden), [])
        self.assertEqual(evaluation.parse_tool_calls(hidden, open_thinking=True), [])
        self.assertEqual(evaluation.parse_tool_calls(hidden + "</think>" + visible, open_thinking=True)[0]["name"],
                         "calculate_math")

    def test_invalid_arguments_never_turn_into_a_successful_default(self):
        from scripts import web_demo

        for dispatch in (evaluation.execute_tool, web_demo.execute_tool):
            for args in ("{", "null", [], {}, {"expression": None}):
                with self.subTest(dispatch=dispatch.__module__, args=args):
                    self.assertIn("error", dispatch("calculate_math", args))
            self.assertNotIn("error", dispatch("get_current_time", {}))

    def test_tool_argument_text_preserves_literal_thought_delimiters(self):
        text = "translate the literal tags <think> and </think>"
        block = "<tool_call>" + json.dumps({"name": "translate_text", "arguments": {"text": text}}) + "</tool_call>"
        self.assertEqual(evaluation.parse_tool_calls(block)[0]["arguments"]["text"], text)
        self.assertEqual(evaluation.parse_tool_calls("<think>" + block), [])
        self.assertEqual(evaluation.parse_tool_calls("<tool_<think>note</think>call>" + block.split(">", 1)[1]), [])

    def test_web_chat_executes_only_the_checked_tools_and_visible_calls(self):
        from streamlit.testing.v1 import AppTest
        from transformers import AutoModelForCausalLM, AutoTokenizer

        root = Path(__file__).resolve().parents[1]
        tokenizer = AutoTokenizer.from_pretrained(str(root / "model"))
        thought = '<think><tool_call>{"name":"calculate_math","arguments":{"expression":"2+2"}}</tool_call></think>'
        weather = '<tool_call>{"name":"get_current_weather","arguments":{"city":"西安"}}</tool_call>'
        math_call = '<tool_call>{"name":"calculate_math","arguments":{"expression":"6*7"}}</tool_call>'
        replies = iter([thought + weather + math_call, "答案是42。"])
        model = Mock()
        model.half.return_value = model.eval.return_value = model.to.return_value = model

        def generate(streamer, **kwargs):
            streamer.on_finalized_text(next(replies, "结束。"), stream_end=True)

        model.generate.side_effect = generate
        with patch.object(AutoModelForCausalLM, "from_pretrained", return_value=model), \
                patch.object(AutoTokenizer, "from_pretrained", return_value=tokenizer):
            app = AppTest.from_file(str(root / "scripts" / "web_demo.py")).run()
            app.checkbox(key="tool_calculate_math").check()
            app.chat_input[0].set_value("请计算 6*7").run(timeout=15)
        self.assertFalse(list(app.exception))
        self.assertEqual(app.session_state["selected_tools"], ["calculate_math"])
        receipts = [json.loads(m["content"]) for m in app.session_state["chat_messages"] if m["role"] == "tool"]
        self.assertEqual(len(receipts), 2)
        self.assertIn("未提供", receipts[0]["error"])
        self.assertEqual(receipts[1], {"result": 42})


if __name__ == "__main__":
    unittest.main()
