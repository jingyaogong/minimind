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
    def replay(self, outputs, thinking_ratio=0, targets=("4",), reward_model=None, tool_name="calculate_math"):
        tokenizer = AutoTokenizer.from_pretrained(str(Path(__file__).resolve().parents[1] / "model"))
        tool = next(t for t in agent.TOOLS if t["function"]["name"] == tool_name)
        prompt = "2+2?" if tool_name == "calculate_math" else "现在几点？"
        prompts = [[{"role": "user", "content": prompt}]]
        turns = iter(outputs)

        def generate(**kwargs):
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
                    result = self.replay([markup, "UTC"], targets=("UTC",), tool_name=name)
                    self.assertEqual(result, ([valid], score, False))
                    self.assertEqual(agent.MOCK_RESULTS[name].call_count, int(valid))
                text_only = agent.calculate_rewards(["现在几点？"], ["UTC"], [["UTC"]], offered, 1, device="cpu",
                                                    turn_outputs_batch=[[markup, "UTC"]])
                self.assertEqual(text_only.item(), score)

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
