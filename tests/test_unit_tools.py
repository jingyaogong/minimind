import unittest

from trainer import train_agent
from scripts import eval_toolcall, web_demo


class UnitToolsTest(unittest.TestCase):
    def test_training_cli_and_web_use_the_same_units(self):
        cases = [
            (0, "celsius", "fahrenheit", 32.0),
            (30, "celsius", "fahrenheit", 86.0),
            (77, "celsius", "fahrenheit", 170.6),
            (33, "fahrenheit", "celsius", 0.5556),
            (32, "fahrenheit", "celsius", 0.0),
            (-40, "celsius", "fahrenheit", -40.0),
            (100, "km", "miles", 62.1371),
            (2, "KG", "pounds", 4.4092),
            (5, "feet", "feet", 5.0),
        ]
        for value, source, target, expected in cases:
            args = {"value": value, "from_unit": source, "to_unit": target}
            with self.subTest(value=value, source=source, target=target):
                trainer = train_agent.execute_tool("unit_converter", args)
                cli = eval_toolcall.execute_tool("unit_converter", args)
                web = web_demo.execute_tool("unit_converter", args)
                self.assertEqual(trainer, {"result": expected})
                self.assertEqual(cli["result"], round(expected, 2))
                self.assertEqual((cli["from"], cli["to"]), (f"{value} {source}", target))
                self.assertEqual(web["result"], f"{value} {source} = {expected} {target}")

    def test_incompatible_units_return_a_tool_error(self):
        args = {"value": 1, "from_unit": "miles", "to_unit": "kg"}
        for dispatch in (train_agent.execute_tool, eval_toolcall.execute_tool, web_demo.execute_tool):
            with self.subTest(module=dispatch.__module__):
                self.assertIn("error", dispatch("unit_converter", args))


if __name__ == "__main__":
    unittest.main()
