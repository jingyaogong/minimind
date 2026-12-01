import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from trainer import train_agent as agent
import torch
from transformers import AutoTokenizer


def call(name, **arguments):
    payload = json.dumps({"name": name, "arguments": arguments}, ensure_ascii=False)
    return f"<tool_call>{payload}</tool_call>"


def score(calls, answer, targets):
    weather = next(t for t in agent.TOOLS if t["function"]["name"] == "get_current_weather")
    return agent.calculate_rewards(
        ["查一下西安的天气"], [answer], [targets], [[weather]], 1, device="cpu",
        turn_outputs_batch=[[*calls, answer]],
    ).item()


class AgentRewardFactsTest(unittest.TestCase):
    def replay(self, outputs, thinking_ratio=0, targets=("4",), reward_model=None,
               tool_name="calculate_math", prompt="2+2?", model_inputs=None):
        tokenizer = AutoTokenizer.from_pretrained(str(Path(__file__).resolve().parents[1] / "model"))
        tool = next(t for t in agent.TOOLS if t["function"]["name"] == tool_name)
        prompts = [[{"role": "user", "content": prompt}]]
        turns = iter(outputs)

        def generate(**kwargs):
            if model_inputs is not None:
                model_inputs.append(tokenizer.decode(kwargs["prompt_ids"][0], skip_special_tokens=False))
            text = next(turns)
            ids = torch.tensor([tokenizer(text, add_special_tokens=False).input_ids + [tokenizer.eos_token_id]])
            return SimpleNamespace(completions=[text], completion_ids=ids, completion_mask=torch.ones_like(ids),
                                   per_token_logps=torch.zeros_like(ids, dtype=torch.float32))

        receipts = []
        with patch.object(agent, "execute_tool", wraps=agent.execute_tool) as dispatch:
            batch = agent.rollout_batch(SimpleNamespace(rollout=generate), tokenizer, prompts, [[tool]], 1,
                                        thinking_ratio=thinking_ratio, device="cpu", tool_outcomes_batch=receipts)
            value = agent.calculate_rewards([prompt], batch[0], [targets], [[tool]], 1, reward_model, device="cpu",
                                            turn_outputs_batch=batch[6], unfinished_batch=batch[7],
                                            tool_outcomes_batch=receipts).item()
            self.assertEqual(dispatch.call_count, len(receipts[0]))
        self.assertEqual(batch[0][0], outputs[-1])
        self.assertEqual(batch[6][0], outputs)
        return receipts[0], value, batch[7][0]

    def test_training_uses_recorded_execution_results_and_can_reward_recovery(self):
        good = call("calculate_math", expression="2+2")
        bad = call("calculate_math", expression="2+")
        hidden = f"<think>{bad}</think>"
        answer = "答案是4。"

        self.assertEqual(self.replay([hidden + good, answer]), ([True], 3.0, False))
        self.assertEqual(self.replay([bad, answer]), ([False], 2.0, False))
        self.assertEqual(self.replay([bad, good, answer]), ([False, True], 2.5, False))

    def test_unclosed_reasoning_neither_dispatches_nor_earns_an_answer_reward(self):
        query = call("calculate_math", expression="2+2")
        for ratio, text in ((1, query), (0, "<think>示例：" + query), (1, "答案是 4。")):
            self.assertEqual(self.replay([text], thinking_ratio=ratio), ([], -0.5, True))
        scorer = Mock()
        self.assertEqual(self.replay(["仍在思考。"], 1, targets=(), reward_model=scorer), ([], -0.5, True))
        scorer.get_score.assert_not_called()
        self.assertEqual(self.replay([query + "</think>" + query, "</think>答案是 4。"], 1), ([True], 3.0, False))
        self.assertEqual(self.replay(["</think>" + query, "答案是 4。"], 1), ([True], 0.0, True))

    def test_one_observation_can_cover_two_ground_truth_facts(self):
        result = agent.execute_tool("get_current_weather", {"location": "西安"}, {"get_current_weather"})
        self.assertEqual((result["temperature"], result["condition"]), ("16°C", "大风"))
        query = call("get_current_weather", location="西安")
        targets = ["16°C", "大风"]
        answer = "西安16°C，大风。"
        self.assertEqual(score([query], answer, targets), 3.0)
        self.assertLessEqual(score([query, query], answer, targets), score([query], answer, targets))

    def test_optional_tool_keeps_malformed_arguments_distinct_from_an_empty_object(self):
        from scripts import eval_toolcall

        name = "get_current_time"
        offered = [[next(t for t in agent.TOOLS if t["function"]["name"] == name)]]
        for fields, valid in (({}, True), ({"arguments": {}}, True), ({"arguments": '{"timezone":"UTC"}'}, True),
                              ({"arguments": None}, False), ({"arguments": []}, False), ({"arguments": "{"}, False),
                              ({"arguments": "null"}, False), ({"arguments": "7"}, False)):
            with self.subTest(fields=fields):
                markup = "<tool_call>" + json.dumps({"name": name, **fields}) + "</tool_call>"
                cli_result = eval_toolcall.execute_tool(eval_toolcall.parse_tool_calls(markup)[0], valid_names={name})
                self.assertEqual("error" not in cli_result, valid)
                score = 3.0 if valid else 2.0
                with patch.dict(agent.MOCK_RESULTS, {name: Mock(wraps=agent.MOCK_RESULTS[name])}):
                    result = self.replay([markup, "UTC"], targets=("UTC",), tool_name=name, prompt="现在几点？")
                    self.assertEqual(result, ([valid], score, False))
                    self.assertEqual(agent.MOCK_RESULTS[name].call_count, int(valid))
                text_only = agent.calculate_rewards(["现在几点？"], ["UTC"], [["UTC"]], offered, 1, device="cpu",
                                                    turn_outputs_batch=[[markup, "UTC"]])
                self.assertEqual(text_only.item(), score)

    def test_long_receipt_delivers_valid_json_to_the_next_turn(self):
        limit = 2048
        overhead = len(json.dumps({"translated_text": ""}))
        for size in (limit, limit + 1):
            with self.subTest(size=size):
                text = "x" * (size - overhead)
                query = call("translate_text", text=text, target_language="chinese")
                inputs = []
                with patch.dict(agent.MOCK_RESULTS, {"translate_text": lambda args: {"translated_text": args["text"]}}):
                    receipts, reward, unfinished = self.replay([query, "完成"], targets=("完成",), tool_name="translate_text",
                                                               prompt="翻译一段文字", model_inputs=inputs)
                content = inputs[1].rsplit("<tool_response>", 1)[1].split("</tool_response>", 1)[0].strip()
                delivered = json.loads(content)
                self.assertLessEqual(len(content), limit)
                self.assertFalse(unfinished)
                if size == limit:
                    self.assertEqual(delivered, {"translated_text": text})
                    self.assertEqual((receipts, reward), ([True], 3.0))
                else:
                    self.assertIn(str(size), delivered["error"])
                    self.assertEqual((receipts, reward), ([False], 2.0))

    def test_direct_answers_are_scored_against_the_available_targets(self):
        prompts = ["2+2?", "2+2?", "Report both values.", "2+2?"]
        answers = ["答案是 12。", "答案是 4。", "第一个值是 4。", "<think>答案是 4。</think>答案是 12。"]
        targets = [["4"], ["4"], ["4", "7"], ["4"]]
        tools = [[next(t for t in agent.TOOLS if t["function"]["name"] == "calculate_math")]] * len(prompts)
        rewards = agent.calculate_rewards(prompts, answers, targets, tools, 1, device="cpu",
                                          tool_outcomes_batch=[[] for _ in prompts])
        self.assertEqual(rewards.tolist(), [0.0, 2.5, 1.25, 0.0])

    def test_open_ended_direct_answer_keeps_its_reward_model_score(self):
        scorer = SimpleNamespace(get_score=lambda messages, answer: 0.75)
        for targets in ([[]], None):
            rewards = agent.calculate_rewards(["hello"], ["你好，很高兴见到你。"], targets, [[]], 1,
                                              reward_model=scorer, device="cpu")
            self.assertEqual(rewards.item(), 1.25)

    def test_commas_can_separate_numeric_answers_or_group_thousands(self):
        self.assertEqual(agent.validate_gt_in_text("16.1111,0.92", ["16.1111", "0.92"]), {"16.1111", "0.92"})
        self.assertEqual(agent.validate_gt_in_text("答案是 2,4。", ["2", "4", "24"]), {"2", "4"})
        self.assertEqual(agent.validate_gt_in_text("1,234.50", ["1234.5", "1", "234.50"]), {"1234.5"})

    def test_temperature_targets_match_the_signed_value_and_scale(self):
        for answer in ("西安16°C，大风。", "西安 16.0 摄氏度，大风。", "16 degrees Celsius，大风。", "16℃，大风。"):
            self.assertEqual(agent.validate_gt_in_text(answer, ["16°C", "大风"]), {"16°C", "大风"})
        for answer in ("116°C", "-16°C", "−16°C", "16℉", "16.5°C", "16"):
            self.assertFalse(agent.validate_gt_in_text(answer, ["16°C"]))
        self.assertEqual(agent.validate_gt_in_text("零下读数为 -4.5 华氏度。", ["-4.50°F"]), {"-4.50°F"})

    def test_clock_targets_compare_calendar_fields_and_whole_minutes(self):
        target = "2025-03-07 14:30:00"
        for answer in (target, "2025-03-07T14:30:00.", "现在是2025年3月7日14时30分0秒。",
                       "2025年03月07日 14:30", "现在是2025年3月7日14点30分。"):
            self.assertEqual(agent.validate_gt_in_text(answer, [target]), {target}, answer)
        for answer in ("2025-03-08 14:30:00", "14:30", "2025-03-07", "12025-03-07 14:30:00",
                       "2025-03-07 14:30:001", "2025-03-07 14:30:00.5", "2025-03-07 14:30:01",
                       "2025年2月30日14时30分", "2025-03-07 14:30:00+09:00"):
            self.assertFalse(agent.validate_gt_in_text(answer, [target]), answer)
        self.assertFalse(agent.validate_gt_in_text("2025年3月7日14时30分。", ["2025-03-07 14:30:01"]))

    def test_clock_targets_retain_explicit_utc_offsets(self):
        expected = "2025-03-07T14:30:00+08:00"
        for answer in ("2025-03-07T06:30:00Z", "2025年3月7日14时30分0秒 +0800"):
            self.assertEqual(agent.validate_gt_in_text(answer, [expected]), {expected}, answer)
        for answer in ("2025-03-07T14:30:00+09:00", "2025-03-07T14:30:00", "2025-03-07T06:30:00+25:00"):
            self.assertFalse(agent.validate_gt_in_text(answer, [expected]), answer)

    def test_training_clock_uses_one_fixed_instant_in_the_requested_zone(self):
        clock = "get_current_time"
        expected = {
            "Asia/Shanghai": "2025-03-07 14:30:00", "America/New_York": "2025-03-07 01:30:00",
            "Europe/London": "2025-03-07 06:30:00", "Asia/Tokyo": "2025-03-07 15:30:00",
            "Europe/Paris": "2025-03-07 07:30:00", "Australia/Sydney": "2025-03-07 17:30:00",
            "UTC": "2025-03-07 06:30:00", "Asia/Kathmandu": "2025-03-07 12:15:00",
            "America/Los_Angeles": "2025-03-06 22:30:00",
        }
        for zone, value in expected.items():
            with self.subTest(zone=zone):
                self.assertEqual(agent.execute_tool(clock, {"timezone": zone}, {clock}),
                                 {"datetime": value, "timezone": zone})
        self.assertEqual(agent.execute_tool(clock, {}, {clock})["datetime"], expected["Asia/Shanghai"])
        for zone in ("Unknown/City", "", None, 7):
            with self.subTest(zone=zone):
                self.assertFalse(agent.CHECK_ARGS[clock]({"timezone": zone}))
                self.assertIn("error", agent.execute_tool(clock, {"timezone": zone}, {clock}))

    def test_clock_digits_do_not_also_answer_an_independent_arithmetic_question(self):
        clock = "2025-03-07 07:30:00"
        targets = [clock, "0"]
        self.assertEqual(agent.validate_gt_in_text(clock, targets), {clock})
        self.assertEqual(agent.validate_gt_in_text(f"时间是 {clock}。4853−4853 = 0。", targets), set(targets))
        self.assertEqual(agent.validate_gt_in_text("2025年3月7日7时30分0秒", targets), {clock})
        self.assertEqual(agent.validate_gt_in_text("计算结果为0。", targets), {"0"})
        rewards = agent.calculate_rewards(["What time is it? Also calculate 4853-4853."] * 2,
                                          [clock, f"{clock}. The difference is 0."], [targets, targets], [[], []],
                                          1, device="cpu", tool_outcomes_batch=[[], []])
        self.assertEqual(rewards.tolist(), [1.25, 2.5])

    def test_different_cities_can_require_two_calls_of_the_same_tool(self):
        queries = [call("get_current_weather", location=city) for city in ("西安", "成都")]
        answer = "西安16°C、大风，成都18°C、小雨。"
        self.assertGreaterEqual(score(queries, answer, ["16°C", "大风", "18°C", "小雨"]), 2.5)

    def test_missing_fact_and_invalid_call_still_cost_reward(self):
        valid = call("get_current_weather", location="西安")
        invalid = call("calculate_math", expression="2+2")
        targets = ["16°C", "大风"]
        full = score([valid], "西安16°C，大风。", targets)
        self.assertLess(score([valid], "西安16°C。", targets), full)
        self.assertLess(score([valid, invalid], "西安16°C，大风。", targets), full)
        self.assertLess(score([valid], "你好，很高兴见到你。", []), score([], "你好，很高兴见到你。", []))


if __name__ == "__main__":
    unittest.main()
