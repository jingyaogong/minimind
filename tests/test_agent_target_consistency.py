import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from dataset.check_agent_targets import check_targets


def row(targets, question="Time?", tools=("clock",), previous=(), final=""):
    messages = [{"role": "system", "content": "", "tools": list(tools)}, *previous,
                {"role": "user", "content": question}, {"role": "assistant", "content": final}]
    return json.dumps({"conversations": messages, "gt": targets}) + "\n"


class AgentTargetConsistencyTest(unittest.TestCase):
    def test_matching_inputs_retain_source_lines_and_counts(self):
        report = check_targets([row(["14:30"]), row([]), row(["07:30"]), row(["14:30"], final="other")])
        self.assertEqual((report["rows"], report["labeled_rows"], report["distinct_labeled_inputs"]), (4, 3, 1))
        self.assertEqual(report["inputs_with_different_targets"], 1)
        self.assertEqual(report["rows_in_these_inputs"], 3)
        self.assertEqual(report["examples"], [{"rows": 3, "variants": [
            {"gt": ["14:30"], "first_line": 1, "rows": 2}, {"gt": ["07:30"], "first_line": 3, "rows": 1}]}])

    def test_tool_order_scope_and_earlier_turns_are_part_of_input(self):
        rows = [row(["a"], tools=["clock", "math"]), row(["b"], tools=["math", "clock"]),
                row(["c"], tools=["clock"]), row(["d"], question="Time in Tokyo?"),
                row(["e"], previous=[{"role": "user", "content": "Use London time"}])]
        self.assertEqual(check_targets(rows)["distinct_labeled_inputs"], 5)
        self.assertEqual(check_targets(rows)["rows_in_these_inputs"], 0)

    def test_target_order_is_ignored_but_repetition_counts(self):
        rows = [row(["x", "y"]), row(["y", "x"]), row(["x", "x", "y"])]
        report = check_targets(rows, examples=0)
        self.assertEqual(report["inputs_with_different_targets"], 1)
        self.assertEqual(report["examples"], [])
        self.assertEqual(len(check_targets(rows)["examples"][0]["variants"]), 2)

    def test_command_exit_codes_and_line_number(self):
        script = Path(__file__).resolve().parents[1] / "dataset" / "check_agent_targets.py"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.jsonl"
            for text, code in [(row(["a"]), 0), (row(["a"]) + row(["b"]), 1), (row([]) + "{", 2)]:
                with self.subTest(code=code):
                    path.write_text(text, encoding="utf-8")
                    result = subprocess.run([sys.executable, str(script), str(path)], capture_output=True, text=True)
                    self.assertEqual(result.returncode, code)
                    if code == 2:
                        self.assertIn("line 2", result.stderr)
                    else:
                        self.assertEqual(json.loads(result.stdout)["inputs_with_different_targets"], code)


if __name__ == "__main__":
    unittest.main()
