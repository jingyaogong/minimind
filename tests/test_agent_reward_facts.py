import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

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
    def test_training_uses_recorded_execution_results_and_can_reward_recovery(self):
        tokenizer = AutoTokenizer.from_pretrained(str(Path(__file__).resolve().parents[1] / "model"))
        math_tool = next(t for t in agent.TOOLS if t["function"]["name"] == "calculate_math")
        prompts = [[{"role": "user", "content": "2+2?"}]]
        good = call("calculate_math", expression="2+2")
        bad = call("calculate_math", expression="2+")
        hidden = f"<think>{bad}</think>"
        answer = "答案是4。"

        def run(outputs):
            turns = iter(outputs)

            def generate(**kwargs):
                text = next(turns)
                ids = torch.tensor([tokenizer(text, add_special_tokens=False).input_ids + [tokenizer.eos_token_id]])
                return SimpleNamespace(completions=[text], completion_ids=ids, completion_mask=torch.ones_like(ids),
                                       per_token_logps=torch.zeros_like(ids, dtype=torch.float32))

            receipts = []
            with patch.object(agent, "execute_tool", wraps=agent.execute_tool) as dispatch:
                batch = agent.rollout_batch(SimpleNamespace(rollout=generate), tokenizer, prompts, [[math_tool]],
                                            1, thinking_ratio=0, device="cpu", tool_outcomes_batch=receipts)
                value = agent.calculate_rewards(["2+2?"], batch[0], [["4"]], [[math_tool]], 1, device="cpu",
                                                turn_outputs_batch=batch[6], unfinished_batch=batch[7],
                                                tool_outcomes_batch=receipts).item()
                self.assertEqual(dispatch.call_count, len(receipts[0]))
            return receipts[0], value

        self.assertEqual(run([hidden + good, answer]), ([True], 3.0))
        self.assertEqual(run([bad, answer]), ([False], 2.0))
        self.assertEqual(run([bad, good, answer]), ([False, True], 2.5))

    def test_one_observation_can_cover_two_ground_truth_facts(self):
        result = agent.execute_tool("get_current_weather", {"location": "西安"}, {"get_current_weather"})
        self.assertEqual((result["temperature"], result["condition"]), ("16°C", "大风"))
        query = call("get_current_weather", location="西安")
        targets = ["16°C", "大风"]
        answer = "西安16°C，大风。"
        self.assertEqual(score([query], answer, targets), 3.0)
        self.assertLessEqual(score([query, query], answer, targets), score([query], answer, targets))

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
